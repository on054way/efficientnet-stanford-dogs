"""Helper untuk class names Stanford Dogs (120 ras)."""
import json
from pathlib import Path

_CLASS_PATH = Path(__file__).resolve().parent.parent / "model" / "class_names.json"


def load_class_names():
    with open(_CLASS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def pretty_breed(raw_name: str) -> str:
    """Ubah 'n02085620-Chihuahua' menjadi 'Chihuahua'."""
    if "-" in raw_name:
        raw_name = raw_name.split("-", 1)[1]
    return raw_name.replace("_", " ").title()


CLASS_NAMES = load_class_names()
PRETTY_NAMES = [pretty_breed(n) for n in CLASS_NAMES]
