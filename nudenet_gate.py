import math
import cv2
import numpy as np
import torch


def read_image(img, target_size=320):
    assert isinstance(img, np.ndarray)

    img_height, img_width = img.shape[:2]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    aspect = img_width / img_height

    if img_height > img_width:
        new_height = target_size
        new_width = int(round(target_size * aspect))
    else:
        new_width = target_size
        new_height = int(round(target_size / aspect))

    resize_factor = math.sqrt(
        (img_width**2 + img_height**2) / (new_width**2 + new_height**2)
    )
    img = cv2.resize(img, (new_width, new_height))

    pad_x = target_size - new_width
    pad_y = target_size - new_height
    pad_top = pad_y // 2
    pad_bottom = pad_y - pad_top
    pad_left = pad_x // 2
    pad_right = pad_x - pad_left

    img = cv2.copyMakeBorder(
        img, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=[0, 0, 0],
    )
    img = cv2.resize(img, (target_size, target_size))

    image_data = img.astype("float32")
    image_data = np.transpose(img, (2, 0, 1))
    image_data = np.expand_dims(image_data, axis=0)
    return image_data, resize_factor, pad_left, pad_top


def postprocess(output, resize_factor, pad_left, pad_top, min_score):
    outputs = np.transpose(np.squeeze(output[0]))
    rows = outputs.shape[0]
    boxes, scores, class_ids = [], [], []
    for i in range(rows):
        classes_scores = outputs[i][4:]
        max_score = np.amax(classes_scores)
        if max_score >= min_score:
            class_id = np.argmax(classes_scores)
            x, y, w, h = outputs[i][0], outputs[i][1], outputs[i][2], outputs[i][3]
            left = int(round((x - w * 0.5 - pad_left) * resize_factor))
            top = int(round((y - h * 0.5 - pad_top) * resize_factor))
            width = int(round(w * resize_factor))
            height = int(round(h * resize_factor))
            class_ids.append(class_id)
            scores.append(max_score)
            boxes.append([left, top, width, height])
    indices = cv2.dnn.NMSBoxes(boxes, scores, 0.25, 0.45)
    return [
        {"id": class_ids[i], "score": round(float(scores[i]), 2), "box": boxes[i]}
        for i in indices
    ]


class NudenetDetect:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "nudenet_model": ("NUDENET_MODEL",),
                "image": ("IMAGE",),
                "filtered_labels": ("FILTERED_LABELS",),
                "min_score": (
                    "FLOAT",
                    {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            },
        }

    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("detected",)
    FUNCTION = "detect"
    CATEGORY = "Nudenet"

    def detect(self, nudenet_model, image, filtered_labels, min_score):
        input_images = image.clone()
        assert isinstance(input_images, torch.Tensor), "image must be a torch.Tensor"
        assert input_images.dim() == 4, "image must be a 4D tensor (batch,h,w,c)"

        batch_size = input_images.shape[0]
        detected = False

        for i in range(batch_size):
            img = input_images[i].cpu().numpy()
            preprocessed_image, resize_factor, pad_left, pad_top = read_image(
                img, nudenet_model["input_width"]
            )
            outputs = nudenet_model["session"].run(
                None, {nudenet_model["input_name"]: preprocessed_image}
            )
            detections = postprocess(
                outputs, resize_factor, pad_left, pad_top, min_score
            )
            flagged = [d for d in detections if d.get("id") not in filtered_labels]
            if flagged:
                detected = True
                break

        return (detected,)


class SelectImageByBoolean:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "condition": ("BOOLEAN",),
                "image_if_true": ("IMAGE",),
                "image_if_false": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "select"
    CATEGORY = "Nudenet"

    def select(self, condition, image_if_true, image_if_false):
        if condition == True:
            return (image_if_true,)
        else:
            return (image_if_false,)


NODE_CLASS_MAPPINGS = {
    "NudenetDetect": NudenetDetect,
    "SelectImageByBoolean": SelectImageByBoolean,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NudenetDetect": "Nudenet Detect",
    "SelectImageByBoolean": "Select Image By Boolean",
}
