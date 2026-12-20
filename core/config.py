"""Process settings. Configure before starting the API or CLI."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR") or ".")
DB_DIR = DATA_DIR / "db"
PAPERS_DIR = DATA_DIR / "papers"
MAX_BYTES = 15 * 1024 * 1024
MAX_PAGES = 300
MAX_CHARACTERS = 1_000_000
MAX_CHUNKS = 2000
ORIGINS = [value.strip() for value in os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",") if value.strip() and value.strip() != "*"]


def prepare_storage():
    for directory in (DB_DIR, PAPERS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def providers_configured():
    google = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    return bool(google and os.getenv("GROQ_API_KEY", "").strip())
