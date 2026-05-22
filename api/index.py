"""Vercel serverless entrypoint.

Vercel mencari handler WSGI bernama `app` di dalam file yang di-route.
File ini sekadar mengekspos ulang aplikasi Flask dari ../app.py.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402  re-export untuk Vercel

# Sentinel agar linter tidak menghapus impor
__all__ = ["app"]

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
