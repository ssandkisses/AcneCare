import os
from dotenv import load_dotenv

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
# Paksa muat file .env secara absolut dari BASE_DIR
load_dotenv(os.path.join(BASE_DIR, ".env"))


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key")

    INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
    SQLALCHEMY_DATABASE_URI = os.environ.get("DATABASE_URL", "sqlite:///acnecare.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    UPLOAD_FOLDER = os.path.join(BASE_DIR, os.environ.get("UPLOAD_FOLDER", "uploads"))
    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH_MB", 8)) * 1024 * 1024

    USE_REAL_MODELS = os.environ.get("USE_REAL_MODELS", "false").lower() == "true"

    SEVERITY_WEIGHTS_DIR = os.path.join(BASE_DIR, "app", "ml", "weights", "severity")
    SKIN_TYPE_WEIGHTS_DIR = os.path.join(BASE_DIR, "app", "ml", "weights", "skin_type")
    SEVERITY_SEEDS = [42, 123, 2026]
    SKIN_TYPE_SEEDS = [42, 123, 2024]

    GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID")
    GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET")