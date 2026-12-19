import base64
from functools import lru_cache
import io
import json
import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

app = Flask(__name__)
APP_DIR = Path(__file__).resolve().parent
FILE_LIMIT = 10 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = 2 * FILE_LIMIT + 64 * 1024
SAMPLE = Path(app.static_folder) / "mri-mau.jpg"
SAMPLE_MASK = Path(app.static_folder) / "mri-mau-mask.png"
SAMPLE_NAME = "brisc2025_test_00006_gl_ax_t1.jpg"
ENSEMBLE_CONFIG = APP_DIR / "weights" / "ensemble.json"
MASK_THRESHOLD = 127.5
CLASS_CODES = {"gl": 1, "me": 2, "pi": 3}
CLASSES = (
    ("Nền", "#000000"),
    ("U thần kinh đệm", "#ffb557"),
    ("U màng não", "#56d5af"),
    ("U tuyến yên", "#b89aff"),
)
GT_COLOR_HEX = "#90ee90"
GT_FILL_RGBA = (144, 238, 144, 115)
GT_BORDER_RGBA = (167, 243, 160, 235)

LEVELS = np.arange(256, dtype=np.uint8).reshape(1, 256)
COLOR_LEVELS = np.rint(255 * np.sqrt(LEVELS / 255)).astype(np.uint8)
ENTROPY_PALETTE = cv2.cvtColor(cv2.applyColorMap(COLOR_LEVELS, cv2.COLORMAP_INFERNO),
                               cv2.COLOR_BGR2RGB).tobytes()
ENTROPY_ALPHA = np.minimum(2 * np.arange(256), 255).astype(np.uint8).tobytes()
MASK_PALETTE = b"".join(bytes.fromhex(color[1:]) for _, color in CLASSES)
GT_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class InvalidImage(ValueError):
    pass


def read_image(stream):
    try:
        with Image.open(stream) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise InvalidImage("Chọn ảnh JPG hoặc PNG.")
            if max(source.size) > 4096 or source.width * source.height > 8_000_000:
                raise InvalidImage("Ảnh vượt quá 8 triệu pixel hoặc có cạnh dài hơn 4096 px.")
            if getattr(source, "is_animated", False):
                raise InvalidImage("Chọn một ảnh tĩnh cho mỗi lần phân đoạn.")
            image = ImageOps.exif_transpose(source)
            if image.mode.startswith("I;16"):
                gray = (np.asarray(image, dtype=np.uint16) >> 8).astype(np.uint8)
                image = Image.fromarray(gray)
            return np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Không đọc được ảnh. Hãy chọn lại tệp JPG hoặc PNG.") from exc


def read_mask(stream, target_size, target_class=None):
    try:
        with Image.open(stream) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise InvalidImage("Tệp mask chuẩn phải có định dạng PNG hoặc JPG.")
            if max(source.size) > 4096 or source.width * source.height > 8_000_000:
                raise InvalidImage("Tệp mask chuẩn vượt quá giới hạn kích thước cho phép.")
            if getattr(source, "is_animated", False):
                raise InvalidImage("Tệp mask chuẩn phải là một ảnh tĩnh.")
            image = ImageOps.exif_transpose(source)
            if image.mode.startswith("I;16"):
                gray = (np.asarray(image, dtype=np.uint16) >> 8).astype(np.uint8)
            else:
                gray = np.asarray(image.convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Không đọc được tệp mask chuẩn.") from exc

    height, width = target_size
    if gray.shape != (height, width):
        gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_NEAREST)

    max_val = int(gray.max()) if gray.size else 0
    if max_val <= 3:
        if target_class in (1, 2, 3) and bool((gray == target_class).any()):
            return gray == target_class
        return gray > 0
    return gray > MASK_THRESHOLD


@lru_cache(maxsize=1)
def mask_search_dirs():
    candidates = []
    env_dir = os.environ.get("BRISC_MASK_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(APP_DIR / "mau_test_segmentation" / "masks")
    for base in (APP_DIR, *list(APP_DIR.parents)[:4]):
        candidates.append(base / "segmentation_task" / "test" / "masks")
        candidates.append(base / "segmentation_task" / "train" / "masks")
    seen = set()
    resolved = []
    for folder in candidates:
        try:
            real = folder.resolve()
        except OSError:
            continue
        if real not in seen and real.is_dir():
            seen.add(real)
            resolved.append(real)
    return tuple(resolved)


def infer_class_id(filename, is_sample=False):
    if is_sample:
        return 1
    name = Path(str(filename or "")).name
    tokens = Path(name).stem.lower().split("_")
    matches = [CLASS_CODES[token] for token in tokens if token in CLASS_CODES]
    unique = set(matches)
    return next(iter(unique)) if len(unique) == 1 else None


def find_auto_mask(filename, is_sample=False):
    if is_sample:
        if SAMPLE_MASK.is_file():
            return SAMPLE_MASK, SAMPLE_NAME.replace(".jpg", ".png"), "auto"
        filename = SAMPLE_NAME
    raw_name = str(filename or "").strip()
    if not raw_name:
        return None, None, None
    safe_name = Path(raw_name).name
    if safe_name in {"", ".", ".."} or "/" in safe_name or "\\" in safe_name:
        return None, None, None
    stem = Path(safe_name).stem
    if not stem or stem in {".", ".."}:
        return None, None, None

    stem_lower = stem.lower()
    for folder in mask_search_dirs():
        for ext in (".png", ".jpg", ".jpeg"):
            try:
                candidate = (folder / f"{stem}{ext}").resolve()
            except OSError:
                continue
            if candidate.is_relative_to(folder) and candidate.is_file():
                return candidate, candidate.name, "auto"
        try:
            for item in folder.iterdir():
                if (item.is_file()
                        and item.suffix.lower() in {".png", ".jpg", ".jpeg"}
                        and item.stem.lower() == stem_lower):
                    return item.resolve(), item.name, "auto"
        except OSError:
            continue
    return None, None, None


def indexed_png(values, palette, **options):
    image = Image.fromarray(values)
    image.putpalette(palette)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **options)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def mask_png(labels):
    return indexed_png(labels, MASK_PALETTE, transparency=0, bits=2)


def gt_mask_png(gt_bin):
    height, width = gt_bin.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    if bool(gt_bin.any()):
        gt_u8 = gt_bin.astype(np.uint8)
        eroded = cv2.erode(gt_u8, GT_KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        border = (gt_u8 > 0) & (eroded == 0)
        rgba[gt_bin] = GT_FILL_RGBA
        rgba[border] = GT_BORDER_RGBA
    image = Image.fromarray(rgba, mode="RGBA")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def entropy_png(levels):
    return indexed_png(levels, ENTROPY_PALETTE, transparency=ENTROPY_ALPHA)


ENTROPY_SCALE_PNG = entropy_png(LEVELS)


def evaluate_prediction(labels, gt_bin, target_class=None):
    if target_class in (1, 2, 3):
        pred_bin = labels == target_class
        class_id = int(target_class)
        class_name = CLASSES[target_class][0]
    else:
        pred_bin = labels > 0
        class_id = None
        class_name = "Toàn bộ vùng u"

    tp = int(np.logical_and(pred_bin, gt_bin).sum())
    fp = int(np.logical_and(pred_bin, ~gt_bin).sum())
    fn = int(np.logical_and(~pred_bin, gt_bin).sum())
    gt_pixels = tp + fn
    pred_pixels = tp + fp
    union = tp + fp + fn
    denom_dice = 2 * tp + fp + fn
    iou = float(tp / union) if union > 0 else 1.0
    dice = float((2 * tp) / denom_dice) if denom_dice > 0 else 1.0
    precision = float(tp / pred_pixels) if pred_pixels > 0 else (1.0 if gt_pixels == 0 else 0.0)
    recall = float(tp / gt_pixels) if gt_pixels > 0 else (1.0 if pred_pixels == 0 else 0.0)
    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "class_id": class_id,
        "class_name": class_name,
    }


@lru_cache(maxsize=1)
def ensemble_fold_count():
    config = json.loads(ENSEMBLE_CONFIG.read_text(encoding="utf-8"))
    return len(config["members"])


@app.get("/")
def index():
    return render_template(
        "index.html",
        classes=CLASSES[1:],
        gt_color=GT_COLOR_HEX,
        entropy_scale=ENTROPY_SCALE_PNG,
        fold_count=ensemble_fold_count(),
    )


@app.get("/lookup-mask")
def lookup_mask():
    is_sample = request.args.get("sample") == "1"
    name = SAMPLE_NAME if is_sample else request.args.get("name", "")
    mask_path, mask_name, source = find_auto_mask(name, is_sample=is_sample)
    class_id = infer_class_id(name, is_sample=is_sample)
    class_name = CLASSES[class_id][0] if class_id in (1, 2, 3) else None
    return jsonify(
        found=mask_path is not None,
        name=mask_name,
        source=source,
        class_id=class_id,
        class_name=class_name,
    )


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(_error):
    return jsonify(error="Tệp tải lên vượt quá dung lượng 10 MB."), 413


@app.post("/predict")
def predict():
    upload = request.files.get("image")
    mask_upload = request.files.get("mask")
    is_sample = False
    source_name = ""
    try:
        if upload is not None and (upload.filename or ""):
            if upload.stream.seek(0, io.SEEK_END) > FILE_LIMIT:
                raise RequestEntityTooLarge()
            upload.stream.seek(0)
            rgb = read_image(upload.stream)
            source_name = upload.filename or ""
        elif request.form.get("sample") == "1":
            is_sample = True
            source_name = SAMPLE_NAME
            with SAMPLE.open("rb") as stream:
                rgb = read_image(stream)
        else:
            raise InvalidImage("Hãy chọn một ảnh MRI.")

        height, width = rgb.shape[:2]
        target_class = infer_class_id(source_name, is_sample=is_sample)
        gt_bin = None
        gt_name = None
        gt_source = None
        if mask_upload is not None and (mask_upload.filename or ""):
            if mask_upload.stream.seek(0, io.SEEK_END) > FILE_LIMIT:
                raise RequestEntityTooLarge()
            mask_upload.stream.seek(0)
            gt_bin = read_mask(mask_upload.stream, (height, width), target_class=target_class)
            gt_name = Path(mask_upload.filename).name
            gt_source = "manual"
        else:
            mask_path, mask_name, source = find_auto_mask(source_name, is_sample=is_sample)
            if mask_path is not None:
                with mask_path.open("rb") as stream:
                    gt_bin = read_mask(stream, (height, width), target_class=target_class)
                gt_name = mask_name
                gt_source = source
    except InvalidImage as exc:
        return jsonify(error=str(exc)), 400

    try:
        from inference import device_label, segment

        labels, entropy = segment(rgb, with_entropy=True)
        device = device_label()
    except Exception:
        app.logger.exception("Lỗi khi phân đoạn ảnh")
        return jsonify(error="Không chạy được mô hình. Xem thông báo trong cửa sổ chạy web."), 500

    counts = np.bincount(labels.ravel(), minlength=len(CLASSES))
    display = cv2.resize(entropy, (width, height), interpolation=cv2.INTER_LINEAR)
    levels = np.rint(display.clip(0, 1) * 255).astype(np.uint8)
    top_k = max(1, entropy.size // 10)
    s_unc = float(np.partition(entropy.ravel(), -top_k)[-top_k:].mean())

    ground_truth = {"found": False}
    if gt_bin is not None:
        ground_truth = {
            "found": True,
            "source": gt_source,
            "name": gt_name,
            "png": gt_mask_png(gt_bin),
            "metrics": evaluate_prediction(labels, gt_bin, target_class=target_class),
        }

    return jsonify(
        mask=mask_png(labels),
        counts=counts.tolist(),
        width=width,
        height=height,
        folds=ensemble_fold_count(),
        device=device,
        ground_truth=ground_truth,
        entropy={
            "png": entropy_png(levels),
            "mean": float(entropy.mean()),
            "max": float(entropy.max()),
            "s_unc": s_unc,
            "grid": list(entropy.shape),
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port)
