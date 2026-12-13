"""Validated Dynamic Black foreground cleanup for TI image generation."""
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

@lru_cache(maxsize=1)
def load_session(weights: Path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(weights), options, providers=['CPUExecutionProvider'])

def finish(image: Image.Image, weights: Path) -> Image.Image:
    rgb = image.convert('RGB')
    a = np.asarray(rgb)
    if not a.any():
        return rgb.copy()
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if np.percentile(border.max(axis=1), 99) <= 7:
        return rgb.copy()
    sample = cv2.resize(a, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    sample = (sample - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
    model = load_session(Path(weights).resolve())
    logits = model.run(None, {model.get_inputs()[0].name: sample.transpose(2, 0, 1)[None]})[0][0, 0]
    alpha = cv2.resize(1 / (1 + np.exp(-np.clip(logits, -40, 40))), rgb.size)
    mask = np.clip((alpha - .08) / .84, 0, 1)
    y = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    solid = alpha > .95
    if solid.any():
        # Apply a bounded shadow adjustment to predominantly dark subjects.
        subject_median = float(np.median(y[solid]))
        weight = np.clip((39 - subject_median) / 26, 0, 1)
        confidence = np.clip((alpha - .80) / .15, 0, 1)
        shadows = 16 * weight * confidence * np.clip((96 - y) / 85, 0, 1)
        a = np.rint(np.clip(a.astype(np.float32) + shadows[..., None], 0, 255)).astype(np.uint8)
    return Image.composite(Image.fromarray(a), Image.new('RGB', rgb.size),
                           Image.fromarray(np.rint(mask * 255).astype(np.uint8)))
