
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from engine.image_processor import prepare_image


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "face_detection_yunet.onnx"
)

INPUT_SIZE = 640
STRIDES = (8, 16, 32)

CONFIDENCE_THRESHOLD = 0.85
NMS_THRESHOLD = 0.30
TOP_K = 5000


def prepare_input(image):
    """Resize without distortion and pad to 640x640."""

    original_width, original_height = image.size

    scale = min(
        INPUT_SIZE / original_width,
        INPUT_SIZE / original_height
    )

    new_width = round(original_width * scale)
    new_height = round(original_height * scale)

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    canvas = Image.new(
        "RGB",
        (INPUT_SIZE, INPUT_SIZE),
        (0, 0, 0)
    )

    pad_x = (INPUT_SIZE - new_width) // 2
    pad_y = (INPUT_SIZE - new_height) // 2

    canvas.paste(resized, (pad_x, pad_y))

    rgb = np.asarray(canvas, dtype=np.uint8)
    bgr = rgb[:, :, ::-1].copy()

    tensor = bgr.astype(np.float32)
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = tensor[None, ...]

    transform = {
        "scale": scale,
        "pad_x": pad_x,
        "pad_y": pad_y,
        "original_width": original_width,
        "original_height": original_height
    }

    return tensor, transform


def decode_outputs(outputs, transform):
    """Decode YuNet bounding boxes and five landmarks."""

    candidates = []

    scale = transform["scale"]
    pad_x = transform["pad_x"]
    pad_y = transform["pad_y"]

    original_width = transform["original_width"]
    original_height = transform["original_height"]

    for level, stride in enumerate(STRIDES):

        cls = outputs[level].reshape(-1)
        obj = outputs[level + 3].reshape(-1)
        bbox = outputs[level + 6].reshape(-1, 4)
        kps = outputs[level + 9].reshape(-1, 10)

        scores = np.sqrt(
            np.clip(cls, 0, 1) *
            np.clip(obj, 0, 1)
        )

        feature_size = INPUT_SIZE // stride

        valid_indices = np.where(
            scores >= CONFIDENCE_THRESHOLD
        )[0]

        for index in valid_indices:

            row = index // feature_size
            col = index % feature_size

            cx = (
                col + bbox[index, 0]
            ) * stride

            cy = (
                row + bbox[index, 1]
            ) * stride

            box_width = (
                np.exp(
                    np.clip(bbox[index, 2], -20, 20)
                ) * stride
            )

            box_height = (
                np.exp(
                    np.clip(bbox[index, 3], -20, 20)
                ) * stride
            )

            # Convert box from model space to original image space.
            x1 = (cx - box_width / 2 - pad_x) / scale
            y1 = (cy - box_height / 2 - pad_y) / scale

            x2 = (cx + box_width / 2 - pad_x) / scale
            y2 = (cy + box_height / 2 - pad_y) / scale

            x1 = float(np.clip(x1, 0, original_width))
            y1 = float(np.clip(y1, 0, original_height))
            x2 = float(np.clip(x2, 0, original_width))
            y2 = float(np.clip(y2, 0, original_height))

            width = x2 - x1
            height = y2 - y1

            if width <= 0 or height <= 0:
                continue

            landmarks = []

            for point in range(5):

                px = (
                    col + kps[index, point * 2]
                ) * stride

                py = (
                    row + kps[index, point * 2 + 1]
                ) * stride

                # Remove padding and reverse resize scale.
                px = (px - pad_x) / scale
                py = (py - pad_y) / scale

                landmarks.append([
                    float(px),
                    float(py)
                ])

            candidates.append({
                "score": float(scores[index]),
                "box": [
                    x1,
                    y1,
                    width,
                    height
                ],
                "landmarks": landmarks
            })

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    candidates = candidates[:TOP_K]

    # Non-Maximum Suppression.
    selected = []

    for candidate in candidates:

        x, y, w, h = candidate["box"]
        suppressed = False

        for existing in selected:

            ex, ey, ew, eh = existing["box"]

            ix1 = max(x, ex)
            iy1 = max(y, ey)

            ix2 = min(x + w, ex + ew)
            iy2 = min(y + h, ey + eh)

            intersection = (
                max(0.0, ix2 - ix1) *
                max(0.0, iy2 - iy1)
            )

            union = (
                w * h +
                ew * eh -
                intersection
            )

            if (
                union > 0 and
                intersection / union >= NMS_THRESHOLD
            ):
                suppressed = True
                break

        if not suppressed:
            selected.append(candidate)

    return selected


def detect_face_region(image_path):

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    image_info = prepare_image(
        image_path,
        max_dimension=1024
    )

    image_file = image_info.get(
        "output_path",
        image_path
    )

    with Image.open(image_file) as source:

        image = source.convert("RGB")

        tensor, transform = prepare_input(image)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    outputs = session.run(
        None,
        {"input": tensor}
    )

    faces = decode_outputs(
        outputs,
        transform
    )

    return {
        "image_width": transform["original_width"],
        "image_height": transform["original_height"],
        "face_detected": len(faces) > 0,
        "detection_method": "YuNet_ONNX_Letterbox",
        "face_count": len(faces),
        "faces": faces
    }


if __name__ == "__main__":

    import json
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage: python -m engine.face_detection IMAGE_PATH"
        )
        sys.exit(1)

    result = detect_face_region(sys.argv[1])

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        )
    )
