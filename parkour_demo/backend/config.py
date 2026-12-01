"""Portable project paths; local secrets and weights remain outside Git."""
import os
from pathlib import Path
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')
load_dotenv(ROOT / 'parkour_demo/.env')
def path(name, default):
    value = Path(os.environ.get(name, str(default))).expanduser()
    return (value if value.is_absolute() else ROOT / value).resolve()
