"""Self-contained NudeNet video gate, following AlejandroMB05/ComfyUI-Nudenet_Addon.

Each flagged frame is replaced; safe frames stay unchanged. No external node packages
are required; the ONNX model is resolved through ComfyUI's Nudenet model paths.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

LABELS = (
    "FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED",
    "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED",
    "ANUS_EXPOSED", "FEET_EXPOSED", "BELLY_COVERED", "FEET_COVERED",
    "ARMPITS_COVERED", "ARMPITS_EXPOSED", "FACE_MALE", "BELLY_EXPOSED",
    "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED",
)
DEFAULT_BLOCKED = {2, 3, 4, 5, 6, 13, 14, 15}


def register_model_path():
    import folder_paths
    # Preserve configured/shared paths and register only the ONNX extension.
    paths, extensions = folder_paths.folder_names_and_paths.get("Nudenet", ([], set()))
    default = str(Path(folder_paths.models_dir) / "Nudenet")
    folder_paths.folder_names_and_paths["Nudenet"] = (
        list(dict.fromkeys([*paths, default])), set(extensions) | {".onnx"},
    )


class TINudenetModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        register_model_path()
        import folder_paths
        return {"required": {"model": (folder_paths.get_filename_list("Nudenet") or ["nudenet.onnx"],)}}

    RETURN_TYPES = ("NUDENET_MODEL",)
    FUNCTION = "load_model"
    CATEGORY = "TI GUI/Video"

    def load_model(self, model):
        register_model_path()
        import folder_paths
        path = folder_paths.get_full_path("Nudenet", model)
        if path is None or not Path(path).is_file():
            raise FileNotFoundError("NudeNet weights missing. Place nudenet.onnx in ComfyUI's configured models/Nudenet directory and restart ComfyUI.")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install onnxruntime in the ComfyUI Python environment for video filtering.") from exc
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise ValueError("Unsupported NudeNet ONNX input; expected one NCHW image input.")
        batch, channels, height, width = inputs[0].shape
        if channels != 3 or not isinstance(height, int) or not isinstance(width, int) or min(height, width) <= 0:
            raise ValueError("NudeNet ONNX input must have three channels and fixed positive dimensions.")
        if inputs[0].type != "tensor(float)":
            raise ValueError("NudeNet ONNX input must use float32 tensors.")
        return ({"session": session, "input_name": inputs[0].name,
                 "height": height, "width": width},)


class TIFilteredLabels:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {label: ("BOOLEAN", {"default": i in DEFAULT_BLOCKED})
                             for i, label in enumerate(LABELS)}}

    RETURN_TYPES = ("FILTERED_LABELS",)
    FUNCTION = "filter_labels"
    CATEGORY = "TI GUI/Video"

    def filter_labels(self, **settings):
        # Match the source workflow: false means exclude/whitelist this label.
        return ([i for i, label in enumerate(LABELS) if not settings.get(label, i in DEFAULT_BLOCKED)],)


def _prepare_frame(frame, height, width):
    import cv2
    # Preserve the base NudeNet preprocessing used by a0f55df.
    rgb = cv2.cvtColor(frame.detach().cpu().numpy().astype(np.float32), cv2.COLOR_BGR2RGB)
    source_h, source_w = rgb.shape[:2]
    scale = min(width / source_w, height / source_h)
    resized_w = max(1, min(width, round(source_w * scale)))
    resized_h = max(1, min(height, round(source_h * scale)))
    resized = cv2.resize(rgb, (resized_w, resized_h))
    padded = np.zeros((height, width, 3), dtype=np.float32)
    top, left = (height - resized_h) // 2, (width - resized_w) // 2
    padded[top:top+resized_h, left:left+resized_w] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None])


def _flagged(outputs, excluded, min_score):
    import cv2
    raw = np.asarray(outputs[0])
    if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] != 4 + len(LABELS):
        raise ValueError("Unsupported NudeNet output; expected [1, 22, detections].")
    if not np.isfinite(raw).all():
        raise ValueError("NudeNet returned non-finite detection values.")
    predictions = raw[0].T
    scores = predictions[:, 4:].max(axis=1)
    candidates = predictions[scores >= min_score]
    if not len(candidates):
        return False
    scores = candidates[:, 4:].max(axis=1)
    classes = candidates[:, 4:].argmax(axis=1)
    boxes = candidates[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.25, 0.45)
    return any(int(classes[int(index)]) not in excluded for index in np.asarray(indices).reshape(-1))


class TINudenetDetect:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"nudenet_model": ("NUDENET_MODEL",), "image": ("IMAGE",),
            "filtered_labels": ("FILTERED_LABELS",),
            "min_score": ("FLOAT", {"default": 0.3, "min": 0, "max": 1, "step": 0.01})}}

    RETURN_TYPES = ("BOOLEAN",)
    FUNCTION = "detect"
    CATEGORY = "TI GUI/Video"

    def detect(self, nudenet_model, image, filtered_labels, min_score):
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] != 3 or min(image.shape) <= 0:
            raise ValueError("Video filtering requires a nonempty RGB IMAGE batch.")
        if not np.isfinite(min_score) or not 0 <= min_score <= 1:
            raise ValueError("NudeNet min_score must be between 0 and 1.")
        import comfy.model_management
        from comfy.utils import ProgressBar
        progress = ProgressBar(len(image))
        excluded = set(filtered_labels)
        flags = []
        for frame in image:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if not torch.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                raise ValueError("Video filter pixels must be finite and normalized to 0–1.")
            data = _prepare_frame(frame, nudenet_model["height"], nudenet_model["width"])
            outputs = nudenet_model["session"].run(None, {nudenet_model["input_name"]: data})
            progress.update(1)
            flags.append(_flagged(outputs, excluded, min_score))
        return (flags,)


class TISelectImageByBoolean:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"condition": ("BOOLEAN", {"forceInput": True}),
                            "image_if_true": ("IMAGE",), "image_if_false": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "select"
    CATEGORY = "TI GUI/Video"

    def select(self, condition, image_if_true, image_if_false):
        count = len(image_if_false)
        flags = [condition] * count if isinstance(condition, bool) else condition
        if len(flags) != count or len(image_if_true) not in (1, count):
            raise ValueError("Filtering must provide one decision per video frame and one or matching replacement frames.")
        if not any(flags):
            return (image_if_false,)
        if image_if_true.shape[-1] != image_if_false.shape[-1]:
            raise ValueError("Replacement and video must have the same color channels.")
        if image_if_true.shape[1:3] != image_if_false.shape[1:3]:
            image_if_true = torch.nn.functional.interpolate(
                image_if_true.movedim(-1, 1), size=image_if_false.shape[1:3],
                mode="bilinear", align_corners=False,
            ).movedim(1, -1)
        output = image_if_false.clone()
        for index, blocked in enumerate(flags):
            if blocked:
                output[index] = image_if_true[0 if len(image_if_true) == 1 else index].to(output)
        return (output,)


class TIBlockedFrame:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                             "height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "render"
    CATEGORY = "TI GUI/Video"

    def render(self, width, height):
        image = Image.new("RGB", (width, height), (24, 24, 24))
        ImageDraw.Draw(image).text((width / 2, height / 2), "CONTENT FILTERED", fill="white", anchor="mm")
        return (torch.from_numpy(np.array(image).astype(np.float32) / 255).unsqueeze(0),)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    TINudenetModelLoader, TIFilteredLabels, TINudenetDetect, TISelectImageByBoolean, TIBlockedFrame,
)}
