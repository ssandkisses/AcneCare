from functools import wraps
from flask import Blueprint, render_template, abort, request, redirect, url_for, flash
from flask_login import login_required, current_user
from sqlalchemy import func, or_

from app.extensions import db, bcrypt
from app.models import User, Analysis

admin_bp = Blueprint("admin", __name__, template_folder="../templates/admin")


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin:
            abort(403)
        return view(*args, **kwargs)

    return wrapped


# Halaman 1: Dashboard Ringkasan Utama
@admin_bp.route("/dashboard")
@login_required
@admin_required
def dashboard():
    total_users = User.query.filter_by(role="user").count()
    total_analyses = Analysis.query.count()

    return render_template(
        "admin/dashboard.html",
        total_users=total_users,
        total_analyses=total_analyses,
    )


# Halaman 2: Manajemen Pengguna (CRUD)
@admin_bp.route("/users")
@login_required
@admin_required
def manage_users():
    search_query = request.args.get("q", "").strip()
    
    base_query = (
        db.session.query(
            User,
            func.count(Analysis.id).label("total_checks")
        )
        .outerjoin(Analysis, User.id == Analysis.user_id)
        .filter(User.role == "user")
    )

    if search_query:
        base_query = base_query.filter(
            or_(
                User.full_name.ilike(f"%{search_query}%"),
                User.email.ilike(f"%{search_query}%")
            )
        )

    users_with_stats = base_query.group_by(User.id).all()

    return render_template(
        "admin/users.html",
        users_with_stats=users_with_stats,
        search_query=search_query,
    )


# Halaman 3: Analitik Sistem & Rekap Diagnostik
@admin_bp.route("/analytics")
@login_required
@admin_required
def analytics():
    severity_breakdown = (
        db.session.query(Analysis.severity_label, func.count(Analysis.id))
        .group_by(Analysis.severity_label)
        .all()
    )
    skin_type_breakdown = (
        db.session.query(Analysis.skin_type_label, func.count(Analysis.id))
        .group_by(Analysis.skin_type_label)
        .all()
    )

    return render_template(
        "admin/analytics.html",
        severity_breakdown=severity_breakdown,
        skin_type_breakdown=skin_type_breakdown,
    )


# Aksi Tambah User
@admin_bp.route("/user/add", methods=["POST"])
@login_required
@admin_required
def add_user():
    full_name = request.form.get("full_name")
    email = request.form.get("email").lower()
    password = request.form.get("password")

    if User.query.filter_by(email=email).first():
        flash("Alamat email tersebut sudah terdaftar dalam sistem.", "danger")
        return redirect(url_for("admin.manage_users"))

    hashed_pw = bcrypt.generate_password_hash(password).decode("utf-8")
    new_user = User(full_name=full_name, email=email, password_hash=hashed_pw, role="user")
    
    db.session.add(new_user)
    db.session.commit()
    flash("Akun pengguna baru berhasil ditambahkan.", "success")
    return redirect(url_for("admin.manage_users"))


# Aksi Edit User
@admin_bp.route("/user/edit/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def edit_user(user_id):
    user = User.query.get_or_404(user_id)
    user.full_name = request.form.get("full_name")
    user.email = request.form.get("email").lower()
    
    new_password = request.form.get("password")
    if new_password:
        user.password_hash = bcrypt.generate_password_hash(new_password).decode("utf-8")

    db.session.commit()
    flash(f"Data pengguna atas nama {user.full_name} berhasil diperbarui.", "success")
    return redirect(url_for("admin.manage_users"))


# Aksi Hapus User
@admin_bp.route("/user/delete/<int:user_id>", methods=["POST"])
@login_required
@admin_required
def delete_user(user_id):
    user = User.query.get_or_404(user_id)
    if user.is_admin:
        flash("Operasi ditolak: Akun Administrator utama tidak dapat dihapus.", "danger")
        return redirect(url_for("admin.manage_users"))

    Analysis.query.filter_by(user_id=user.id).delete()
    db.session.delete(user)
    db.session.commit()
    flash("Data pengguna dan riwayat analisis terkait berhasil dihapus.", "success")
    return redirect(url_for("admin.manage_users"))