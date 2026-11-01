import json
import os

# PENTING: Izinkan OAuth menggunakan HTTP di localhost (127.0.0.1:5000)
os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

from flask import Blueprint, render_template, redirect, url_for, flash, request, session
from flask_login import login_user, logout_user, login_required, current_user

from app import oauth
from app.extensions import db, bcrypt
from app.models import User, Analysis

auth_bp = Blueprint("auth", __name__, template_folder="../templates/auth")


def _save_guest_scan_to_account(user_id: int):
    """Menyimpan data hasil scan tamu dari session ke tabel database akun baru."""
    pending = session.pop("pending_guest_scan", None)
    session.pop("guest_scan_preview", None)

    if pending:
        analysis = Analysis(
            user_id=user_id,
            image_filename=pending["image_filename"],
            severity_label=pending["severity_label"],
            severity_confidence=pending["severity_confidence"],
            skin_type_label=pending["skin_type_label"],
            skin_type_confidence=pending["skin_type_confidence"],
            recommendation_json=json.dumps(pending["recommendation"]),
        )
        db.session.add(analysis)
        db.session.commit()
        return analysis.id
    return None


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        if current_user.is_admin:
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        error = None
        if not full_name or not email or not password:
            error = "Semua kolom wajib diisi."
        elif password != confirm_password:
            error = "Konfirmasi password tidak cocok."
        elif len(password) < 8:
            error = "Password minimal 8 karakter."
        elif User.query.filter_by(email=email).first():
            error = "Email sudah terdaftar. Silakan login."

        if error:
            flash(error, "danger")
            return render_template("auth/register.html", full_name=full_name, email=email)

        password_hash = bcrypt.generate_password_hash(password).decode("utf-8")
        user = User(full_name=full_name, email=email, password_hash=password_hash)
        db.session.add(user)
        db.session.commit()

        login_user(user)

        claimed_id = _save_guest_scan_to_account(user.id)

        flash("Akun berhasil dibuat dan Anda telah masuk!", "success")
        if claimed_id:
            return redirect(url_for("analysis.result", analysis_id=claimed_id))

        if user.is_admin:
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("main.dashboard"))

    return render_template("auth/register.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        if current_user.is_admin:
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        user = User.query.filter_by(email=email).first()
        if user and bcrypt.check_password_hash(user.password_hash, password):
            login_user(user, remember=remember)

            claimed_id = _save_guest_scan_to_account(user.id)

            if user.is_admin:
                return redirect(url_for("admin.dashboard"))

            # Jika baru login sehabis scan di landing page, langsung buka hasil scannya
            if claimed_id:
                return redirect(url_for("analysis.result", analysis_id=claimed_id))

            next_page = request.args.get("next")
            return redirect(next_page or url_for("main.dashboard"))

        flash("Email atau password salah.", "danger")
        return render_template("auth/login.html", email=email)

    return render_template("auth/login.html")


@auth_bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Berhasil logout.", "success")
    return redirect(url_for("main.landing"))


@auth_bp.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        current_password = request.form.get("current_password", "")
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        if full_name:
            current_user.full_name = full_name
        if email and email != current_user.email:
            if User.query.filter_by(email=email).first():
                flash("Email sudah dipakai akun lain.", "danger")
                return render_template("profile.html")
            current_user.email = email

        if current_password:
            if not bcrypt.check_password_hash(current_user.password_hash, current_password):
                flash("Password saat ini salah.", "danger")
                return render_template("profile.html")
            if new_password != confirm_password:
                flash("Konfirmasi password baru tidak cocok.", "danger")
                return render_template("profile.html")
            if len(new_password) < 8:
                flash("Password baru minimal 8 karakter.", "danger")
                return render_template("profile.html")
            current_user.password_hash = bcrypt.generate_password_hash(new_password).decode("utf-8")

        db.session.commit()
        flash("Profil berhasil diperbarui.", "success")
        return redirect(url_for("auth.profile"))

    return render_template("profile.html")


@auth_bp.route("/login/google")
def google_login():
    redirect_uri = url_for("auth.google_callback", _external=True)
    return oauth.google.authorize_redirect(redirect_uri)


@auth_bp.route("/google/callback")
def google_callback():
    try:
        token = oauth.google.authorize_access_token()
        user_info = token.get("userinfo")
        if not user_info:
            user_info = oauth.google.userinfo()
    except Exception as e:
        flash(f"Gagal menghubungkan akun Google: {str(e)}", "danger")
        return redirect(url_for("auth.login"))

    if not user_info or not user_info.get("email"):
        flash("Tidak dapat menemukan informasi email dari Google.", "danger")
        return redirect(url_for("auth.login"))

    email = user_info["email"].lower()
    full_name = user_info.get("name") or email.split("@")[0]
    picture_url = user_info.get("picture")

    user = User.query.filter_by(email=email).first()

    if not user:
        random_pass = os.urandom(16).hex()
        password_hash = bcrypt.generate_password_hash(random_pass).decode("utf-8")
        user = User(full_name=full_name, email=email, password_hash=password_hash)
        db.session.add(user)
        db.session.commit()

    login_user(user)

    claimed_id = _save_guest_scan_to_account(user.id)

    if picture_url:
        session["google_avatar"] = picture_url

    flash(f"Berhasil masuk sebagai {user.full_name}.", "success")
    if claimed_id:
        return redirect(url_for("analysis.result", analysis_id=claimed_id))

    if user.is_admin:
        return redirect(url_for("admin.dashboard"))
    return redirect(url_for("main.dashboard"))