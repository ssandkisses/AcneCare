import os
import shutil
import tempfile
import time
from flask import Flask
from PIL import Image
from config import Config
from app.extensions import db, login_manager, bcrypt
from authlib.integrations.flask_client import OAuth

oauth = OAuth()


def _warmup_pipeline(pipeline, app):
    sample_path = os.path.join(app.root_path, "static", "assets", "warmup_face.jpg")
    tmp_path = None
    prev_skip = getattr(pipeline, "skip_face_gate", False)
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name

        if os.path.exists(sample_path):
            shutil.copy2(sample_path, tmp_path)
            pipeline.skip_face_gate = prev_skip
        else:
            Image.new("RGB", (640, 640), color=(180, 150, 130)).save(tmp_path, format="JPEG")
            pipeline.skip_face_gate = True

        t0 = time.perf_counter()
        pipeline.run(tmp_path)
        elapsed = time.perf_counter() - t0
        print(f"[WARMUP] Pipeline dipanaskan saat startup dalam {elapsed:.2f} detik")
    except Exception as e:
        print(f"[WARMUP] Gagal melakukan warm-up pipeline saat startup: {e}")
    finally:
        pipeline.skip_face_gate = prev_skip
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    os.makedirs(config_class.INSTANCE_DIR, exist_ok=True)

    db.init_app(app)
    login_manager.init_app(app)
    bcrypt.init_app(app)

    # Inisialisasi OAuth Google
    oauth.init_app(app)
    
    # Bersihkan client_id dan client_secret dari sisa kutip/spasi
    client_id = str(app.config.get("GOOGLE_CLIENT_ID") or "").strip().strip('"').strip("'")
    client_secret = str(app.config.get("GOOGLE_CLIENT_SECRET") or "").strip().strip('"').strip("'")

    # CETAK DEBUG KE TERMINAL:
    print("\n" + "="*50)
    print("CEK OAUTH CREDENTIALS:")
    print("CLIENT_ID     :", client_id if client_id else "KOSONG/NONE!")
    print("CLIENT_SECRET :", ("TERBACA (Panjang: " + str(len(client_secret)) + ")") if client_secret else "KOSONG/NONE!")
    print("="*50 + "\n")

    oauth.register(
        name="google",
        client_id=client_id,
        client_secret=client_secret,
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={
            "scope": "openid email profile"
        }
    )
    
    from app.models import User

    @login_manager.user_loader
    def load_user(user_id):
        return db.session.get(User, int(user_id))

    # --- blueprints ---
    from app.main.routes import main_bp
    from app.auth.routes import auth_bp
    from app.analysis.routes import analysis_bp
    from app.admin.routes import admin_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp, url_prefix="/auth")
    app.register_blueprint(analysis_bp, url_prefix="/analysis")
    app.register_blueprint(admin_bp, url_prefix="/admin")

    # --- ML pipeline, built once and stashed on the app object ---
    from app.ml.pipeline import AcneCarePipeline

    with app.app_context():
        print("DEBUG config URI:", app.config["SQLALCHEMY_DATABASE_URI"])
        print("DEBUG resolved engine URL:", db.engine.url)
        app.pipeline = AcneCarePipeline(app.config)
        _warmup_pipeline(app.pipeline, app)
        db.create_all()

    return app