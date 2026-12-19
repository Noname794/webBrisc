import gc
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from model import V56Cascade


WEIGHTS = Path(__file__).resolve().parent / "weights"
CONFIG = json.loads((WEIGHTS / "ensemble.json").read_text(encoding="utf-8"))
INFERENCE_LOCK = Lock()
GPU_CACHE_MIN_BYTES = 6 * 1024 * 1024 * 1024
_GPU_CACHE = None
_LAST_DEVICE = None


def get_device():
    requested = os.environ.get("BRISC_DEVICE", "").strip().lower()
    if requested == "gpu":
        requested = "cuda"
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_label():
    if _LAST_DEVICE is not None:
        return _LAST_DEVICE
    return "GPU" if get_device().type == "cuda" else "CPU"


@lru_cache(maxsize=1)
def verified_members():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    members = CONFIG["members"]
    if not members:
        raise ValueError("ensemble.json không có checkpoint nào.")
    total_weight = sum(float(member["weight"]) for member in members)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Tổng trọng số trong ensemble.json phải lớn hơn 0.")
    verified = []
    for member in members:
        path = WEIGHTS / member["file"]
        with path.open("rb") as checkpoint:
            digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        if digest != member["sha256"]:
            raise ValueError(f"Checkpoint sai mã SHA-256: {path.name}")
        verified.append((path, float(member["weight"]) / total_weight))
    return tuple(verified)


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    del state


def prepare_image(rgb):
    size = CONFIG["image_size"]
    image = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    image = (image - image.mean()) / max(float(image.std()), 1e-6)
    chw = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def member_probability(model, image):
    size = image.shape[-2:]
    total = image.new_zeros((1, 4, *size), dtype=torch.float32)
    for scale in CONFIG["scales"]:
        view = image if size == (scale, scale) else F.interpolate(
            image, size=(scale, scale), mode="bilinear", align_corners=False
        )
        for flip in (False, True):
            logits = model(view.flip(-1) if flip else view).float()
            if flip:
                logits = logits.flip(-1)
            if logits.shape[-2:] != size:
                logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
            total.add_(logits.softmax(dim=1))
    probability = total / (2 * len(CONFIG["scales"]))
    if not torch.isfinite(probability).all():
        raise FloatingPointError("Xác suất phân đoạn không hữu hạn.")
    return probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-7)


def class_map(probability):
    other = np.array([0, 2, 3], dtype=np.uint8)
    labels = other[probability[other].argmax(axis=0)]
    labels[probability[1] >= CONFIG["glioma_threshold"]] = 1
    return labels


def entropy4(probability):
    log_probability = np.log(np.maximum(probability, 1e-7))
    return -(probability * log_probability).sum(axis=0) / math.log(4)


def _can_cache_on_gpu(device):
    if device.type != "cuda":
        return False
    try:
        return torch.cuda.get_device_properties(device).total_memory >= GPU_CACHE_MIN_BYTES
    except RuntimeError:
        return False


def _clear_gpu_cache():
    global _GPU_CACHE
    if _GPU_CACHE is not None:
        _GPU_CACHE = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _get_gpu_ensemble(members, device):
    global _GPU_CACHE
    key = str(device)
    if _GPU_CACHE is not None and _GPU_CACHE[0] == key:
        return _GPU_CACHE[1]
    _clear_gpu_cache()
    loaded = []
    try:
        for path, weight in members:
            model = V56Cascade().to(device).eval()
            load_weights(model, path)
            loaded.append((model, weight))
    except Exception:
        del loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    _GPU_CACHE = (key, tuple(loaded))
    return _GPU_CACHE[1]


def _run_cached_gpu_ensemble(members, image_cpu, device):
    image = None
    probability = None
    try:
        ensemble = _get_gpu_ensemble(members, device)
        image = image_cpu.to(device)
        probability = image.new_zeros((1, 4, *image.shape[-2:]), dtype=torch.float32)
        for model, weight in ensemble:
            probability.add_(member_probability(model, image), alpha=weight)
        probability = probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-7)
        return probability[0].cpu().numpy()
    finally:
        del image, probability


def _run_streaming_ensemble(members, image_cpu, device):
    image = None
    probability = None
    model = None
    try:
        image = image_cpu.to(device)
        probability = image.new_zeros((1, 4, *image.shape[-2:]), dtype=torch.float32)
        model = V56Cascade().to(device).eval()
        for path, weight in members:
            load_weights(model, path)
            probability.add_(member_probability(model, image), alpha=weight)
        probability = probability / probability.sum(dim=1, keepdim=True).clamp_min(1e-7)
        return probability[0].cpu().numpy()
    finally:
        del model, image, probability
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.inference_mode()
def segment(rgb, *, with_entropy=False):
    global _LAST_DEVICE
    with INFERENCE_LOCK:
        members = verified_members()
        image_cpu = prepare_image(rgb)
        requested = os.environ.get("BRISC_DEVICE", "").strip()
        device = get_device()
        probability = None
        if _can_cache_on_gpu(device):
            try:
                probability = _run_cached_gpu_ensemble(members, image_cpu, device)
                _LAST_DEVICE = "GPU"
            except RuntimeError:
                _clear_gpu_cache()
                probability = None
        if probability is None:
            try:
                probability = _run_streaming_ensemble(members, image_cpu, device)
                _LAST_DEVICE = "GPU" if device.type == "cuda" else "CPU"
            except RuntimeError:
                if requested or device.type != "cuda":
                    raise
                gc.collect()
                torch.cuda.empty_cache()
                probability = _run_streaming_ensemble(members, image_cpu, torch.device("cpu"))
                _LAST_DEVICE = "CPU"
    height, width = rgb.shape[:2]
    labels = cv2.resize(class_map(probability), (width, height), interpolation=cv2.INTER_NEAREST)
    if with_entropy:
        return labels, entropy4(probability)
    return labels
