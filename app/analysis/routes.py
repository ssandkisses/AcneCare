import json
import os
import uuid

from flask import (
    Blueprint,
    render_template,
    redirect,
    url_for,
    flash,
    request,
    current_app,
    abort,
    send_from_directory,
)
from flask_login import login_required, current_user
from PIL import Image, UnidentifiedImageError
from werkzeug.utils import secure_filename

from app.extensions import db
from app.models import Analysis

analysis_bp = Blueprint("analysis", __name__, template_folder="../templates/analysis")

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}


def _allowed_file(filename: str) -> bool:
    # Sanitasi filename menggunakan secure_filename untuk mengecek ekstensi aman
    clean_name = secure_filename(filename)
    ext = clean_name.rsplit(".", 1)[-1].lower() if "." in clean_name else ""
    return ext in current_app.config.get("ALLOWED_EXTENSIONS", {"png", "jpg", "jpeg"})


def _is_valid_image_file(file_storage) -> bool:
    mimetype = (file_storage.mimetype or "").lower()
    if mimetype not in ALLOWED_MIME_TYPES:
        return False

    stream = file_storage.stream
    pos = stream.tell()
    try:
        stream.seek(0)
        with Image.open(stream) as img:
            img.verify()
            fmt = (img.format or "").upper()
            return fmt in {"JPEG", "PNG"}
    except (UnidentifiedImageError, OSError, ValueError):
        return False
    finally:
        stream.seek(pos)


@analysis_bp.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            flash("Silakan pilih file gambar terlebih dahulu.", "danger")
            return redirect(url_for("analysis.upload"))

        # Sanitasi nama file untuk mencegah path traversal attack (../)
        safe_filename = secure_filename(file.filename)
        if not _allowed_file(safe_filename) or not _is_valid_image_file(file):
            flash("Format file tidak didukung. Gunakan JPG, JPEG, atau PNG.", "danger")
            return redirect(url_for("analysis.upload"))

        # Generate UUID nama berkas fisik
        ext = safe_filename.rsplit(".", 1)[-1].lower()
        stored_name = f"{uuid.uuid4().hex}.{ext}"
        stored_path = os.path.join(current_app.config["UPLOAD_FOLDER"], stored_name)
        file.save(stored_path)

        # Jalankan Multi-Model Pipeline (MediaPipe Gate -> YOLOv8 conf 0.125 + EfficientNet-B0 + ResNet50 -> KBS)
        result = current_app.pipeline.run(stored_path)

        # Jika MediaPipe menolak citra (non-wajah)
        if not result.success:
            if os.path.exists(stored_path):
                os.remove(stored_path)
            flash(result.error, "warning")
            return redirect(url_for("analysis.upload"))

        # Ekstraksi jumlah lesi YOLOv8 secara aman (memeriksa atribut objek maupun dictionary)
        lesion_cnt = 0
        if hasattr(result, "lesion_count"):
            lesion_cnt = result.lesion_count
        elif hasattr(result, "yolo_lesion_count"):
            lesion_cnt = result.yolo_lesion_count
        elif isinstance(result, dict):
            lesion_cnt = result.get("lesion_count", result.get("yolo_lesion_count", 0))

        # Data severity (hybrid): label akhir + jejak keputusan CNN vs YOLO
        sev = result.severity
        cnn_label = sev.get("cnn_label", sev["label"])
        cnn_conf = sev.get("cnn_confidence", sev["confidence"])

        # Simpan data ke Database SQLite & Tangani transaksi rollback jika terjadi kegagalan
        try:
            analysis = Analysis(
                user_id=current_user.id,
                image_filename=stored_name,
                lesion_count=lesion_cnt,  # Hitungan lesi YOLOv8 tersimpan dengan benar
                severity_label=sev["label"],  # label AKHIR (setelah safety net)
                severity_confidence=cnn_conf,  # keyakinan CNN pada prediksinya sendiri
                cnn_severity_label=cnn_label,
                yolo_corrected=bool(sev.get("corrected_by_yolo", False)),
                severity_probs_json=json.dumps(sev.get("probabilities", {})),
                skin_type_label=result.skin_type["label"],
                skin_type_confidence=result.skin_type["confidence"],
                recommendation_json=json.dumps(result.recommendation),
            )
            db.session.add(analysis)
            db.session.commit()
        except Exception as e:
            # Rollback transaksi DB dan hapus berkas gambar fisik agar tidak menjadi orphan file
            db.session.rollback()
            if os.path.exists(stored_path):
                os.remove(stored_path)
            current_app.logger.error(f"Gagal menyimpan data analisis ke DB: {e}")
            flash(
                "Terjadi kesalahan sistem saat menyimpan data analisis. Silakan coba lagi.",
                "danger",
            )
            return redirect(url_for("analysis.upload"))

        return redirect(url_for("analysis.result", analysis_id=analysis.id))

    return render_template("analysis/upload.html")


@analysis_bp.route("/result/<int:analysis_id>")
@login_required
def result(analysis_id):
    analysis = db.session.get(Analysis, analysis_id)
    if analysis is None or (
        analysis.user_id != current_user.id and not current_user.is_admin
    ):
        abort(404)

    recommendation = json.loads(analysis.recommendation_json)

    # Probabilitas 4 kelas dari CNN (baris lama sebelum migrasi tidak punya data ini)
    probs = {}
    if analysis.severity_probs_json:
        try:
            probs = json.loads(analysis.severity_probs_json)
        except ValueError:
            probs = {}

    return render_template(
        "analysis/result.html", analysis=analysis, rec=recommendation, probs=probs
    )


@analysis_bp.route("/uploads/<path:filename>")
@login_required
def uploaded_file(filename):
    return send_from_directory(current_app.config["UPLOAD_FOLDER"], filename)


@analysis_bp.route("/history")
@login_required
def history():
    page = request.args.get("page", 1, type=int)
    severity_filter = request.args.get("severity", "", type=str)
    skin_filter = request.args.get("skin", "", type=str)

    # Query dasar khusus user yang sedang login
    query = current_user.analyses

    # Terapkan filter backend secara global dari database
    if severity_filter:
        query = query.filter(Analysis.severity_label.ilike(f"%{severity_filter}%"))
    if skin_filter:
        query = query.filter(Analysis.skin_type_label.ilike(f"%{skin_filter}%"))

    # Urutkan berdasarkan yang terbaru
    pagination = query.order_by(Analysis.created_at.desc()).paginate(
        page=page, per_page=10, error_out=False
    )

    return render_template(
        "analysis/history.html",
        pagination=pagination,
        current_severity=severity_filter,
        current_skin=skin_filter,
    )


@analysis_bp.route("/delete/<int:analysis_id>", methods=["POST"])
@login_required
def delete(analysis_id):
    # Ambil nomor halaman saat ini dari parameter URL (jika ada, default ke 1)
    current_page = request.args.get("page", 1, type=int)

    analysis = db.session.get(Analysis, analysis_id)
    if analysis is None or (
        analysis.user_id != current_user.id and not current_user.is_admin
    ):
        abort(404)

    # 1. Hapus file fisik gambar dari folder uploads jika ada
    if analysis.image_filename:
        file_path = os.path.join(
            current_app.config["UPLOAD_FOLDER"], analysis.image_filename
        )
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError as e:
                current_app.logger.error(f"Gagal menghapus file {file_path}: {e}")

    # 2. Hapus data permanen dari database
    try:
        db.session.delete(analysis)
        db.session.commit()
        flash("Riwayat analisis dan foto berhasil dihapus.", "success")
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Gagal menghapus riwayat analisis dari DB: {e}")
        flash("Gagal menghapus riwayat dari database.", "danger")

    # Redirect kembali ke halaman riwayat sesuai dengan halaman aktif sebelumnya
    return redirect(url_for("analysis.history", page=current_page))