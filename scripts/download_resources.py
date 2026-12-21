#!/usr/bin/env python3
"""Download/verify the external NLP resources (spaCy model + WordNet)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
)


def ensure_spacy() -> None:
    import spacy

    try:
        spacy.load("en_core_web_sm")
        print("spaCy en_core_web_sm already installed")
        return
    except OSError:
        pass
    print("spaCy model missing; trying python -m spacy download")
    result = subprocess.run(
        [sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=False
    )
    if result.returncode == 0:
        return
    uv = shutil.which("uv")
    if uv:
        subprocess.run([uv, "pip", "install", "--python", sys.executable, MODEL_URL], check=False)
    else:
        print(f"Install the model manually with:\n  pip install {MODEL_URL}")


def ensure_nltk() -> None:
    import nltk

    target = ROOT / "data" / "nltk_data"
    target.mkdir(parents=True, exist_ok=True)
    for package in ("wordnet", "omw-1.4"):
        nltk.download(package, download_dir=str(target), quiet=False)


def main() -> int:
    ensure_spacy()
    ensure_nltk()
    print("Resources ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
