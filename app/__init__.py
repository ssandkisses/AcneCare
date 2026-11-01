import os
from flask import Flask
from config import Config
from app.extensions import db, login_manager, bcrypt
from authlib.integrations.flask_client import OAuth

oauth = OAuth()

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
        db.create_all()

    return app