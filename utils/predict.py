"""Prediction utilities — TFLite-first model loading.

Project ini sekarang hanya menyertakan file .tflite (quantized) di folder model/.
File .keras / .h5 TIDAK disertakan karena terlalu besar untuk serverless.

Strategi loading (backward-compatible):
- Prioritas 1: .tflite  (default, satu-satunya yang ada di repo)
- Prioritas 2: .keras   (fallback kalau user tambah manual untuk dev lokal)
- Prioritas 3: .h5      (legacy fallback)
- Kalau semua tidak ada → raise FileNotFoundError dengan pesan jelas.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .classes import CLASS_NAMES, PRETTY_NAMES

# HEIC/HEIF (foto iPhone) opsional — kalau pillow-heif terinstal, otomatis aktif.
# Tanpa ini, file .heic akan ditolak dengan pesan instruksi install.
try:
    from pillow_heif import register_heif_opener  # type: ignore

    register_heif_opener()
    _HEIC_SUPPORTED = True
except ImportError:
    _HEIC_SUPPORTED = False

IMG_SIZE = 224
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
PER_CLASS_METRICS_PATH = MODEL_DIR / "per_class_metrics.json"

_per_class_cache: dict[str, dict] | None = None


def _load_per_class_metrics() -> dict[str, dict]:
    """Lazy-load per-class metrics dari per_class_metrics.json.

    Return dict kosong kalau file belum ada (notebook belum di-rerun untuk
    mengekspor). Frontend akan gracefully degrade — bagian metrik per-kelas
    sekedar tidak ditampilkan.
    """
    global _per_class_cache
    if _per_class_cache is None:
        try:
            with open(PER_CLASS_METRICS_PATH, "r", encoding="utf-8") as f:
                _per_class_cache = json.load(f)
        except FileNotFoundError:
            _per_class_cache = {}
    return _per_class_cache


class ModelBackend:
    """Wrapper agar inference cara TFLite dan Keras seragam dari sisi pemanggil."""

    def __init__(self):
        self.kind: str = "none"
        self.model = None
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self._load()

    def _load(self):
        tflite_path = MODEL_DIR / "best_model_50E.tflite"
        keras_path = MODEL_DIR / "best_model_50E.keras"
        h5_path = MODEL_DIR / "best_model_50E.h5"

        if tflite_path.exists():
            self._load_tflite(tflite_path)
        elif keras_path.exists():
            self._load_keras(keras_path)
        elif h5_path.exists():
            self._load_keras(h5_path)
        else:
            raise FileNotFoundError(
                f"Tidak ada file model di {MODEL_DIR}. "
                "Letakkan best_model_50E.keras / .h5 / .tflite di sana. "
                "Untuk Vercel, jalankan: python scripts/convert_to_tflite.py --quantize"
            )

    def _load_tflite(self, path: Path):
        # Cari interpreter TFLite dari salah satu package yang tersedia:
        #   1. ai-edge-litert  (pengganti resmi tflite-runtime, Python 3.12+)
        #   2. tflite-runtime  (legacy, hanya Python ≤3.11)
        #   3. tensorflow.lite (TF penuh, fallback untuk dev lokal Windows)
        Interpreter = None
        try:
            from ai_edge_litert.interpreter import Interpreter as _Interp  # type: ignore

            Interpreter = _Interp
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite_interpreter  # type: ignore

                Interpreter = tflite_interpreter.Interpreter
            except ImportError:
                try:
                    import tensorflow as tf  # type: ignore

                    Interpreter = tf.lite.Interpreter
                except ImportError as e:
                    raise ImportError(
                        "Tidak bisa load .tflite: ai-edge-litert, tflite-runtime, "
                        "maupun tensorflow tidak terinstal. "
                        "Install salah satu: 'pip install ai-edge-litert' (Python 3.12+) "
                        "atau 'pip install tensorflow' (semua OS)."
                    ) from e

        self.interpreter = Interpreter(model_path=str(path))
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.kind = "tflite"
        print(f"[model] Loaded TFLite: {path.name}")

    def _load_keras(self, path: Path):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            from tensorflow.keras.models import load_model  # type: ignore
        except ImportError as e:
            raise ImportError(
                f"TensorFlow tidak terinstal, tapi hanya {path.name} yang tersedia. "
                "Solusi: jalankan 'python scripts/convert_to_tflite.py --quantize' di lingkungan "
                "yang punya TensorFlow, lalu deploy ulang dengan model .tflite. "
                "Untuk dev lokal, 'pip install -r requirements.txt'."
            ) from e

        self.model = load_model(str(path), compile=False)
        self.kind = "keras"
        print(f"[model] Loaded Keras: {path.name}")

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "tflite":
            self.interpreter.set_tensor(self.input_details[0]["index"], x.astype(np.float32))
            self.interpreter.invoke()
            return self.interpreter.get_tensor(self.output_details[0]["index"])[0]
        return self.model.predict(x, verbose=0)[0]


_backend: ModelBackend | None = None


def get_backend() -> ModelBackend:
    global _backend
    if _backend is None:
        _backend = ModelBackend()
    return _backend


def _efficientnet_preprocess(arr: np.ndarray) -> np.ndarray:
    """Replika tf.keras.applications.efficientnet.preprocess_input.

    Pada Keras 2.x+ untuk EfficientNet, preprocess_input mengembalikan x apa adanya
    karena rescaling (x / 255 + normalisasi ImageNet) sudah di-bake ke dalam graph
    model. Implementasi manual ini hanya memastikan dtype float32 — aman dipakai
    baik di TFLite maupun Keras inference.
    """
    return arr.astype(np.float32)


def _detect_image_kind(data: bytes) -> str:
    """Deteksi tipe konten dari magic bytes — supaya kita bisa kasih pesan
    error yang spesifik (bukan sekedar 'cannot identify image file').

    Return label deskriptif: "empty" | "svg" | "html" | "jpeg" | "png" |
    "gif" | "webp" | "bmp" | "tiff" | "heic" | "avif" | "isobmff" | "unknown".
    """
    if not data:
        return "empty"

    # Format teks (SVG/HTML) bisa punya BOM/whitespace di depan
    stripped = data.lstrip(b"\xef\xbb\xbf \t\r\n")
    low = stripped[:16].lower()
    if low.startswith(b"<?xml") or low.startswith(b"<svg"):
        return "svg"
    if low.startswith(b"<!doctype") or low.startswith(b"<html") or low.startswith(b"<head"):
        return "html"

    head = data[:16]
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"GIF87a") or head.startswith(b"GIF89a"):
        return "gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:2] == b"BM":
        return "bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    # ISOBMFF container (HEIC/HEIF/AVIF): bytes 4..8 = "ftyp", brand di 8..12
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12].lower()
        if brand in (b"heic", b"heix", b"hevc", b"mif1", b"msf1", b"heim", b"heis"):
            return "heic"
        if brand in (b"avif", b"avis"):
            return "avif"
        return "isobmff"
    return "unknown"


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """PIL bytes → array (1, 224, 224, 3) ready untuk EfficientNetB0.

    Raises ValueError dengan pesan user-friendly untuk format yang tidak
    didukung — caller (Flask endpoint) akan return 400, bukan 500.
    """
    kind = _detect_image_kind(image_bytes)

    if kind == "empty":
        raise ValueError(
            "Gambar kosong (0 bytes). Coba pilih file lain atau drag ulang."
        )
    if kind == "html":
        raise ValueError(
            "Yang diterima adalah halaman HTML, bukan gambar. "
            "Banyak situs (Pinterest, Instagram, dll) memblokir akses gambar "
            "dari website lain. Solusi: klik kanan gambar -> Save Image As, "
            "lalu upload sebagai file."
        )
    if kind == "svg":
        # Frontend mestinya sudah convert SVG -> PNG via canvas. Kalau SVG bytes
        # nyampe ke sini, biasanya karena user pakai endpoint /predict via
        # image_url yang URL-nya .svg (langsung dari Wikipedia/Wikimedia, dll).
        raise ValueError(
            "SVG via URL belum didukung di server. Untuk file lokal, drag/upload "
            "langsung -- browser akan convert otomatis ke PNG. Untuk URL .svg, "
            "buka URL-nya di browser dulu, klik kanan -> Save Image As, lalu upload."
        )
    if kind == "heic" and not _HEIC_SUPPORTED:
        raise ValueError(
            "Format HEIC/HEIF (foto iPhone) belum didukung di server ini. "
            "Solusi: install dengan `pip install pillow-heif`, atau convert "
            "foto ke JPG dulu (di iPhone: Settings -> Camera -> Formats -> Most Compatible)."
        )

    try:
        img = Image.open(io.BytesIO(image_bytes))
        # .load() memaksa decode penuh — kalau gambar truncated/corrupt,
        # error muncul di sini (di dalam try-block), bukan diam-diam nanti.
        img.load()
    except UnidentifiedImageError:
        raise ValueError(
            f"Format gambar tidak dikenali (terdeteksi: {kind}, ukuran: {len(image_bytes)} bytes). "
            "Format yang didukung: JPG, PNG, WebP, AVIF, BMP, GIF, TIFF."
        )
    except (OSError, SyntaxError) as e:
        # PIL melempar OSError untuk file truncated/corrupt.
        raise ValueError(
            f"Gambar rusak atau tidak lengkap ({type(e).__name__}: {e}). "
            "Coba file lain atau download ulang."
        )

    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32)
    arr = _efficientnet_preprocess(arr)
    return np.expand_dims(arr, axis=0)


def predict_top_k(image_bytes: bytes, k: int = 5) -> list[dict]:
    """Return top-k prediksi sebagai list of {rank, label, confidence_percent}."""
    x = preprocess_image_bytes(image_bytes)
    backend = get_backend()
    probs = backend.predict(x)

    # Stable softmax kalau model output logits — kalau sudah softmax (kasus notebook), tetap valid.
    if not np.isclose(np.sum(probs), 1.0, atol=1e-2):
        e = np.exp(probs - np.max(probs))
        probs = e / np.sum(e)

    per_class = _load_per_class_metrics()

    top_idx = np.argsort(probs)[::-1][:k]
    results = []
    for rank, idx in enumerate(top_idx, start=1):
        raw_label = CLASS_NAMES[idx]
        stats = per_class.get(raw_label)
        # Sediakan metrik per-kelas (precision/recall/F1/support) supaya UI
        # bisa menampilkan "performa model untuk ras ini di data uji".
        # Kalau per_class_metrics.json belum ada (notebook belum di-rerun),
        # field-nya cuma None — frontend tinggal skip rendering.
        class_metrics = (
            {
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1_score": stats["f1_score"],
                "support": stats["support"],
            }
            if stats
            else None
        )
        results.append(
            {
                "rank": rank,
                "label": PRETTY_NAMES[idx],
                "raw_label": raw_label,
                "confidence_percent": round(float(probs[idx]) * 100, 2),
                "class_metrics": class_metrics,
            }
        )
    return results
