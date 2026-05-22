"""Flask web app — Klasifikasi Ras Anjing EfficientNetB0 (Stanford Dogs, 120 kelas).

Mendukung:
- Upload file gambar (POST /predict, multipart/form-data).
- Snapshot kamera (POST /predict, base64 data URL).
- Drag-and-drop URL dari website lain (POST /predict, image_url).
- Endpoint metrik evaluasi (GET /metrics).
- Halaman utama (GET /).

Bisa dijalankan di localhost (python app.py) atau lewat WSGI di Vercel.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import logging
import os
import re
import socket
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from flask import Flask, jsonify, render_template, request
from PIL import UnidentifiedImageError

from utils.predict import predict_top_k

# Setup logging: pastikan traceback muncul di terminal walau Flask debug mode off.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("dogapp")

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB
URL_FETCH_TIMEOUT = 7  # detik

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


def _load_metrics() -> dict:
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _decode_data_url(data_url: str) -> bytes:
    """Ambil bagian base64 dari data URL (data:image/png;base64,XXXX)."""
    # Trim whitespace/newline yang kadang muncul dari clipboard
    data_url = data_url.strip()
    match = re.match(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", data_url, re.DOTALL)
    if not match:
        raise ValueError(
            "Format data URL tidak valid — harus dimulai dengan "
            "'data:image/...;base64,'."
        )
    try:
        return base64.b64decode(match.group(1), validate=False)
    except Exception as e:
        raise ValueError(f"Gagal decode base64: {e}")


def _is_safe_url(url: str) -> tuple[bool, str]:
    """Validasi URL untuk mencegah SSRF.

    Hanya izinkan http/https publik. Block internal IPs (loopback, private,
    link-local, multicast) agar tidak bisa dipakai untuk mengakses
    metadata cloud / service internal.
    """
    try:
        parsed = urlparse(url)
    except Exception:
        return False, "URL tidak valid"

    if parsed.scheme not in ("http", "https"):
        return False, "URL hanya boleh http atau https"
    if not parsed.hostname:
        return False, "URL tidak punya hostname"

    try:
        # Resolve ke IP untuk cek private/loopback
        ip_str = socket.gethostbyname(parsed.hostname)
        ip = ipaddress.ip_address(ip_str)
    except (socket.gaierror, ValueError):
        return False, "Tidak bisa resolve hostname"

    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
        return False, "URL menunjuk ke alamat internal"

    return True, ""


def _fetch_image_from_url(url: str) -> bytes:
    """Ambil gambar dari URL eksternal dengan proteksi SSRF dan size limit."""
    ok, msg = _is_safe_url(url)
    if not ok:
        raise ValueError(msg)

    req = urllib.request.Request(
        url,
        headers={
            # User-Agent biasa supaya tidak diblok server gambar (banyak CDN
            # nolak request tanpa UA).
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            ),
            "Accept": "image/*,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=URL_FETCH_TIMEOUT) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower().split(";")[0].strip()

            # Reject EARLY kalau jelas-jelas bukan gambar — banyak situs
            # (Pinterest, Instagram, Twitter, blog dengan hotlink protection)
            # kasih HTML/login page kalau request gambar tanpa cookie/referer
            # yang valid. Daripada download lalu PIL bingung, kasih pesan jelas.
            if content_type and not (
                content_type.startswith("image/")
                or content_type == "application/octet-stream"
                or content_type == "binary/octet-stream"
            ):
                raise ValueError(
                    f"URL mengembalikan '{content_type}', bukan gambar. "
                    "Kemungkinan situs memblokir hotlink (umum di Pinterest, "
                    "Instagram, dll). Coba: klik kanan gambar di browser -> "
                    "'Save Image As' -> upload sebagai file."
                )

            # Baca dengan size limit
            data = resp.read(MAX_UPLOAD_BYTES + 1)
            if len(data) > MAX_UPLOAD_BYTES:
                raise ValueError(f"Ukuran gambar melebihi {MAX_UPLOAD_BYTES // (1024*1024)}MB")
            if len(data) == 0:
                raise ValueError("Server tidak mengembalikan data gambar (0 bytes)")
            return data
    except urllib.error.HTTPError as e:
        raise ValueError(
            f"Gagal ambil gambar (HTTP {e.code} {e.reason}). "
            "Coba upload file langsung kalau situs memblokir akses langsung."
        )
    except urllib.error.URLError as e:
        raise ValueError(f"Gagal akses URL: {e.reason}")
    except TimeoutError:
        raise ValueError(f"Timeout saat mengambil gambar (>{URL_FETCH_TIMEOUT} detik)")


@app.route("/")
def index():
    return render_template("index.html", metrics=_load_metrics())


@app.route("/metrics")
def metrics():
    return jsonify(_load_metrics())


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        image_bytes: bytes | None = None
        preview_data_url: str | None = None

        # 1) Upload file via multipart/form-data
        if "file" in request.files and request.files["file"].filename:
            file = request.files["file"]
            image_bytes = file.read()
            if not image_bytes:
                # Bisa terjadi kalau drag-drop dari browser tab lain (CORS),
                # atau file di-rename/dihapus sebelum upload selesai.
                return jsonify({
                    "error": (
                        "File yang di-upload kosong (0 bytes). "
                        "Coba pilih ulang file, atau drag dari File Explorer "
                        "(bukan dari tab browser lain)."
                    )
                }), 400
            mime = file.mimetype or "image/jpeg"
            preview_data_url = (
                f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
            )

        # 2) JSON body: kamera (data URL base64) atau URL eksternal
        elif request.is_json:
            payload = request.get_json(silent=True) or {}

            # 2a) Snapshot kamera (data URL base64)
            data_url = payload.get("image")
            image_url = payload.get("image_url")

            if data_url:
                image_bytes = _decode_data_url(data_url)
                preview_data_url = data_url
            # 2b) URL eksternal (drag-drop dari website lain)
            elif image_url:
                image_bytes = _fetch_image_from_url(image_url)
                # Bikin preview data URL agar konsisten dengan upload file
                # (frontend bisa render gambar di kartu hasil).
                mime = "image/jpeg"  # default; PIL akan tetap decode apa pun
                preview_data_url = (
                    f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")
                )
            else:
                return jsonify({"error": "Body JSON harus berisi 'image' atau 'image_url'"}), 400

        if not image_bytes:
            return jsonify({"error": "Tidak ada gambar yang dikirim"}), 400

        if len(image_bytes) > MAX_UPLOAD_BYTES:
            return jsonify({"error": "Ukuran gambar melebihi 8MB"}), 413

        # Ukur waktu inference (di luar I/O & preprocessing pure model time bisa
        # dihitung di predict_top_k kalau perlu, untuk UX di sini cukup wall-clock).
        t0 = time.perf_counter()
        top_k = predict_top_k(image_bytes, k=5)
        inference_ms = round((time.perf_counter() - t0) * 1000, 1)

        return jsonify(
            {
                "predictions": top_k,
                "preview": preview_data_url,
                "metrics": _load_metrics(),
                "inference_ms": inference_ms,
            }
        )

    except FileNotFoundError as e:
        logger.error("FileNotFoundError di /predict: %s", e)
        return jsonify({"error": str(e)}), 500
    except UnidentifiedImageError as e:
        # Format gambar tidak dikenali PIL — ini SALAH CLIENT (file rusak / format
        # tidak didukung), bukan bug server. Return 400 dengan pesan jelas.
        logger.warning("UnidentifiedImageError di /predict: %s", e)
        return jsonify({
            "error": (
                "Format gambar tidak dikenali. Format yang didukung: "
                "JPG, PNG, WebP, AVIF, BMP, GIF, TIFF. "
                "Untuk foto iPhone (.heic), convert ke JPG dulu."
            )
        }), 400
    except ValueError as e:
        # 400 = kesalahan client (URL invalid, gambar rusak, dll) — log warning saja
        logger.warning("ValueError di /predict: %s", e)
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # pragma: no cover - safety net untuk runtime errors
        # Print FULL TRACEBACK ke terminal supaya bug bisa di-diagnose dari log
        logger.error("Exception di /predict:\n%s", traceback.format_exc())
        return jsonify({"error": f"Internal error: {type(e).__name__}: {e}"}), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Ukuran file melebihi batas (8MB)"}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
