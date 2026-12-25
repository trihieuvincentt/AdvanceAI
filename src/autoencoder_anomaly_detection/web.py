from __future__ import annotations

import base64
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from autoencoder_anomaly_detection.autoencoder import Autoencoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = PROJECT_ROOT / "app"
CHECKPOINT_ROOT = PROJECT_ROOT / "outputs" / "checkpoints"
THRESHOLDS_PATH = PROJECT_ROOT / "outputs" / "thresholds.json"
MODEL_LATENT_DIMS = {"ae_latent16": 16, "ae_latent64": 64}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
IMAGE_SIZE = 28

app = FastAPI(title="AdvanceAI image analysis")


@lru_cache(maxsize=2)
def load_model(model_key: str) -> tuple[Autoencoder, float]:
    if model_key not in MODEL_LATENT_DIMS:
        raise ValueError(f"Unsupported model: {model_key}")

    checkpoint_path = CHECKPOINT_ROOT / f"{model_key}.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path.name}")
    if not THRESHOLDS_PATH.is_file():
        raise FileNotFoundError("Model thresholds have not been generated.")

    thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    configuration = thresholds.get(model_key)
    if not isinstance(configuration, dict) or configuration.get("selected_percentile") != 95:
        raise ValueError(f"A P95 threshold is not configured for {model_key}.")

    threshold = float(configuration["selected_threshold"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    latent_dim = MODEL_LATENT_DIMS[model_key]
    if int(checkpoint["latent_dim"]) != latent_dim:
        raise ValueError(f"Checkpoint does not match {model_key}.")

    model = Autoencoder(latent_dim=latent_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, threshold


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise HTTPException(
                    status_code=400,
                    detail="Chỉ hỗ trợ ảnh PNG hoặc JPG.",
                )
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Ảnh có kích thước quá lớn để phân tích.",
                )
            grayscale = image.convert("L").resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                Image.Resampling.BILINEAR,
            )
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413,
            detail="Ảnh có kích thước quá lớn để phân tích.",
        ) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Tệp tải lên không phải ảnh PNG hoặc JPG hợp lệ.",
        ) from exc

    pixels = np.asarray(grayscale, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)


def encode_reconstruction(tensor: torch.Tensor) -> str:
    pixels = tensor.squeeze().cpu().numpy()
    image = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
    image = image.resize((IMAGE_SIZE * 10, IMAGE_SIZE * 10), Image.Resampling.NEAREST)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


@app.get("/api/health")
def health() -> dict[str, object]:
    missing = [
        path.name
        for path in (THRESHOLDS_PATH, *(CHECKPOINT_ROOT / f"{key}.pth" for key in MODEL_LATENT_DIMS))
        if not path.is_file()
    ]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Thiếu tệp mô hình hoặc ngưỡng: {', '.join(missing)}",
        )
    return {"status": "ok", "models": list(MODEL_LATENT_DIMS)}


@app.post("/api/analyze")
def analyze(
    image: UploadFile = File(...),
    model: str = Form("ae_latent16"),
    threshold: str = Form("P95"),
) -> dict[str, object]:
    if threshold != "P95":
        raise HTTPException(status_code=422, detail="Chỉ hỗ trợ ngưỡng P95.")
    if model not in MODEL_LATENT_DIMS:
        raise HTTPException(status_code=422, detail="Mô hình được chọn không hợp lệ.")

    image_bytes = image.file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Vui lòng chọn một ảnh để phân tích.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Kích thước ảnh tối đa là 10 MB.")
    input_tensor = preprocess_image(image_bytes)

    try:
        autoencoder, selected_threshold = load_model(model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Không thể tải cấu hình mô hình: {exc}",
        ) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Không thể nạp tệp mô hình: {exc}",
        ) from exc

    with torch.inference_mode():
        reconstructed = autoencoder(input_tensor)
        reconstruction_error = float((input_tensor - reconstructed).square().mean().item())

    return {
        "prediction": "anomaly" if reconstruction_error > selected_threshold else "normal",
        "reconstruction_error": reconstruction_error,
        "threshold": selected_threshold,
        "reconstructed_image": encode_reconstruction(reconstructed[0, 0]),
        "model": model,
    }


app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="web")
