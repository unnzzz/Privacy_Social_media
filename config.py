import os
from pathlib import Path


def _database_url():
    """Normalize Render's DATABASE_URL for SQLAlchemy."""
    url = os.environ.get("DATABASE_URL")
    if not url and os.environ.get("APP_ENV", "development").lower() == "production":
        raise RuntimeError("Set DATABASE_URL to a managed PostgreSQL connection string in production.")
    if not url:
        url = "sqlite:///app.db"
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    # SQLAlchemy 2.1 defaults postgresql:// to psycopg (v3). This project
    # installs psycopg2-binary, so select that driver explicitly.
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


class Config:
    ENVIRONMENT = os.environ.get("APP_ENV", "development").lower()
    SECRET_KEY = os.environ.get("SECRET_KEY")
    if not SECRET_KEY:
        if ENVIRONMENT == "production":
            raise RuntimeError("SECRET_KEY must be set in production.")
        SECRET_KEY = "local-development-only-change-me"

    SQLALCHEMY_DATABASE_URI = _database_url()
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    # Cookie protections are enabled automatically for HTTPS production hosts.
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = ENVIRONMENT == "production"
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SECURE = ENVIRONMENT == "production"

    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", 25 * 1024 * 1024))
    DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent / "instance"))
    KNOWN_FACES_DIR = DATA_DIR / "known_faces"
    RECORDINGS_DIR = DATA_DIR / "recordings"

    # HoloLens Device Portal settings. Keep credentials in host secrets, never source.
    HOLOLENS_HOST = os.environ.get("HOLOLENS_HOST")
    HOLOLENS_USERNAME = os.environ.get("HOLOLENS_USERNAME")
    HOLOLENS_PASSWORD = os.environ.get("HOLOLENS_PASSWORD")

    MAIL_SERVER = os.environ.get("MAIL_SERVER", "smtp.gmail.com")
    MAIL_PORT = int(os.environ.get("MAIL_PORT", "587"))
    MAIL_USE_TLS = os.environ.get("MAIL_USE_TLS", "true").lower() == "true"
    MAIL_USERNAME = os.environ.get("MAIL_USERNAME")
    MAIL_PASSWORD = os.environ.get("MAIL_PASSWORD")

    CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
    CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", CELERY_BROKER_URL)
