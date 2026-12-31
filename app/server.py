"""Nefes AI web arayüzü.

Çalıştırma (proje kök dizininden):
    python -m uvicorn app.server:app
"""

import base64
import io
import json
import mimetypes
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from app.xray_check import XrayCheck
from src.data.dataset import CLASS_NAMES, get_transforms
from src.gradcam import GradCAM, load_model, predict, target_layer

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "app" / "config.json").read_text(encoding="utf-8"))
MAX_BYTES = 20 * 1024 * 1024
CAM_GRID = 64          # Tarayıcıya gönderilen ısı haritası boyutu

# Windows kayıt defteri bu türleri yanlış bildirebiliyor
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("text/javascript", ".js")

app = FastAPI(title="Nefes AI")
lock = Lock()
is_chest_xray = XrayCheck()


@lru_cache(maxsize=None)
def get_model(key: str):
    return load_model(ROOT / "checkpoints" / CONFIG["models"][key]["file"])


def available() -> list[str]:
    return [k for k, m in CONFIG["models"].items() if (ROOT / "checkpoints" / m["file"]).exists()]


class NotChestXray(Exception):
    pass


def open_image(data: bytes) -> Image.Image:
    """Saydam alanlar beyaz zemine oturtulur (logo, ekran çizimi)."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image.convert("RGB")


def analyze(key: str, data: bytes, force: bool) -> dict:
    image = open_image(data)
    suitable = is_chest_xray(image)
    if not suitable and not force:
        raise NotChestXray
    image = image.convert("L")
    with lock:
        model, name = get_model(key)
        p = float(predict(model, image)[1])
        x = get_transforms(model.img_size, train=False)(image).unsqueeze(0)
        x = x.to(next(model.parameters()).device)
        cam_fn = GradCAM(model, target_layer(model, name))
        try:
            cams = {c: cam_fn(x, i) for i, c in enumerate(CLASS_NAMES)}
        finally:
            cam_fn.remove()

    grids = {}
    for c, cam in cams.items():
        small = Image.fromarray((cam * 255).astype(np.uint8)).resize((CAM_GRID, CAM_GRID), Image.BILINEAR)
        grids[c] = base64.b64encode(small.tobytes()).decode()
    return {
        "model": key,
        "p": p,
        "threshold": model.threshold,
        "label": CLASS_NAMES[int(p >= model.threshold)],
        "grid": CAM_GRID,
        "cams": grids,
        "suitable": suitable,
    }


@app.get("/api/modeller")
def models():
    keys = available()
    default = CONFIG["default_model"]
    return {
        "default": default if default in keys else (keys[0] if keys else None),
        "models": [{"key": k, **CONFIG["models"][k]} for k in keys],
    }


@app.post("/api/analiz/{key}")
async def analysis(key: str, request: Request, zorla: bool = False):
    if key not in available():
        raise HTTPException(404, "Bu modelin dosyası checkpoints klasöründe yok.")
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Dosya 20 MB sınırını aşıyor.")
    try:
        return await run_in_threadpool(analyze, key, bytes(data), zorla)
    except NotChestXray:
        return JSONResponse({"detail": "Göğüs röntgeni değil", "rejected": True}, status_code=422)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Dosya açılamadı. JPEG veya PNG bir görüntü seçin.")


app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True))
