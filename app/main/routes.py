import os
import uuid
from flask import (
    Blueprint, render_template, request, redirect, url_for, 
    flash, current_app, session
)
from flask_login import login_required, current_user
from sqlalchemy import func

from app.extensions import db
from app.models import Analysis

main_bp = Blueprint("main", __name__)


def _allowed_file(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in current_app.config.get("ALLOWED_EXTENSIONS", {"png", "jpg", "jpeg"})


# 1. Landing Page untuk Pengunjung / Tamu
@main_bp.route("/")
def landing():
    guest_result = session.get("guest_scan_preview")
    return render_template("landing.html", guest_result=guest_result)


# 2. Beranda Resmi Pengguna (Hello, User)
@main_bp.route("/dashboard")
@login_required
def dashboard():
    user_analyses = current_user.analyses
    total_scans = user_analyses.count()
    
    recent_analyses = (
        user_analyses.order_by(Analysis.created_at.desc())
        .limit(5)
        .all()
    )

    # Menghitung rata-rata severity_confidence dari database secara dinamis
    avg_conf_val = (
        db.session.query(func.avg(Analysis.severity_confidence))
        .filter(Analysis.user_id == current_user.id)
        .scalar()
    )
    
    # Jika ada data, ubah ke persentase (misal 0.924 -> 92.4%), jika belum ada set 0.0
    avg_confidence = round(avg_conf_val * 100, 1) if avg_conf_val is not None else 0.0

    return render_template(
        "main/dashboard.html", 
        recent_analyses=recent_analyses, 
        total_scans=total_scans,
        avg_confidence=avg_confidence
    )


# 3. Scan Cepat Tamu
@main_bp.route("/guest-scan", methods=["POST"])
def guest_scan():
    file = request.files.get("image")
    if not file or file.filename == "":
        flash("Silakan pilih file foto wajah terlebih dahulu.", "warning")
        return redirect(url_for("main.landing"))

    if not _allowed_file(file.filename):
        flash("Format file tidak didukung. Gunakan JPG, JPEG, atau PNG.", "danger")
        return redirect(url_for("main.landing"))

    ext = file.filename.rsplit(".", 1)[-1].lower()
    stored_name = f"guest_{uuid.uuid4().hex[:10]}.{ext}"
    stored_path = os.path.join(current_app.config["UPLOAD_FOLDER"], stored_name)
    file.save(stored_path)

    result = current_app.pipeline.run(stored_path)
    if not result.success:
        if os.path.exists(stored_path):
            os.remove(stored_path)
        flash(result.error, "warning")
        return redirect(url_for("main.landing"))

    session["guest_scan_preview"] = {
        "image_filename": stored_name,
        "severity_label": result.severity["label"],
        "severity_confidence": result.severity["confidence"],
        "skin_type_label": result.skin_type["label"],
        "skin_type_confidence": result.skin_type["confidence"],
        "recommendation": result.recommendation
    }
    session["pending_guest_scan"] = session["guest_scan_preview"]

    return redirect(url_for("main.landing"))