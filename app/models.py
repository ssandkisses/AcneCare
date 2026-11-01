from datetime import datetime
from flask_login import UserMixin
from app.extensions import db


class User(db.Model, UserMixin):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="user")  # "user" | "admin"
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    analyses = db.relationship(
        "Analysis", backref="user", lazy="dynamic", cascade="all, delete-orphan"
    )

    @property
    def is_admin(self):
        return self.role == "admin"

    def __repr__(self):
        return f"<User {self.email}>"


class Analysis(db.Model):
    __tablename__ = "analyses"

    id = db.Column(db.Integer, primary_key=True)
    # Nullable=True agar scan tamu/guest dapat disimpan sementara bila diperlukan
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True, index=True)

    image_filename = db.Column(db.String(255), nullable=False)

    # --- Object Detection & Counting (YOLOv8, YOLO_CONF = 0.125) ---
    lesion_count = db.Column(db.Integer, nullable=False, default=0)

    # --- Severity (Ensemble EfficientNet-B0 / Mild, Moderate, Severe, Very Severe) ---
    severity_label = db.Column(db.String(30), nullable=False)
    # Keyakinan (softmax ensemble) CNN pada prediksinya SENDIRI. Konsisten di semua baris;
    # kalau hasil dikoreksi YOLO, label akhir bisa berbeda dari cnn_severity_label.
    severity_confidence = db.Column(db.Float, nullable=False)

    # --- Transparansi hybrid CNN + YOLO (safety net) ---
    cnn_severity_label = db.Column(db.String(30), nullable=True)   # label asli dari CNN
    yolo_corrected = db.Column(db.Boolean, nullable=False, default=False, server_default=db.text("0"))
    severity_probs_json = db.Column(db.Text, nullable=True)        # probabilitas 4 kelas dari CNN

    # --- Skin type (ResNet50 / Dry, Oily) ---
    skin_type_label = db.Column(db.String(20), nullable=False)
    skin_type_confidence = db.Column(db.Float, nullable=False)

    # KBS output, stored as JSON-serialized text
    recommendation_json = db.Column(db.Text, nullable=False)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)

    def __repr__(self):
        return f"<Analysis {self.id} user={self.user_id} lesions={self.lesion_count} {self.severity_label}/{self.skin_type_label}>"