
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")


class Config:

    # Require a secret key from the environment
    SECRET_KEY = os.getenv("SECRET_KEY")

    if not SECRET_KEY:
        raise RuntimeError(
            "SECRET_KEY is missing. Add it to your .env file."
        )

    # SQLite database location
    DATABASE_PATH = BASE_DIR / "database" / "linkshield.db"

    # Maximum request size: 2 MB
    MAX_CONTENT_LENGTH = 2 * 1024 * 1024

    # Debug mode is enabled only when explicitly configured
    DEBUG = os.getenv(
        "FLASK_DEBUG", "False"
    ).strip().lower() == "true"

    # Local demonstration uses HTTP
    SESSION_COOKIE_SECURE = False

    # Session security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    # Prevent unnecessary JSON key sorting
    JSON_SORT_KEYS = False
