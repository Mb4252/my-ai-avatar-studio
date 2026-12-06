
"""Pipeline for YuNet face detection and 468-point Face Mesh."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

from engine.face_detection import detect_face_region


PROJECT_ROOT = Path(__file__).resolve().parent.parent

FACE_MESH_ROOT = (
    PROJECT_ROOT
    / "tools"
    / "mediapipe-face-mesh-onnx"
)

FACE_MESH_MODEL = (
    FACE_MESH_ROOT
    / "weights"
    / "face_mesh_Nx3x192x192.onnx"
)

if not FACE_MESH_MODEL.is_file():
    raise FileNotFoundError(
        f"Face Mesh model not found: {FACE_MESH_MODEL}"
    )

if str(FACE_MESH_ROOT) not in sys.path:
    sys.path.insert(0, str(FACE_MESH_ROOT))

from models.onnx_model import FaceMesh


_mesh_model = None


def get_face_mesh_model():
    """Load Face Mesh once and reuse the ONNX session."""

    global _mesh_model

    if _mesh_model is None:
        _mesh_model = FaceMesh(
            model_path=str(FACE_MESH_MODEL),
            providers=["CPUExecutionProvider"],
        )

    return _mesh_model


def load_image_bgr(image_path):
    """Load an image as a BGR NumPy array without OpenCV."""

    try:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source)
            image = image.convert("RGB")

            rgb = np.asarray(
                image,
                dtype=np.uint8,
            )

            return rgb[:, :, ::-1].copy()

    except Exception as error:
        raise ValueError(
            f"Could not read image: {error}"
        ) from error


def analyze_face_mesh(
    image_path,
    margin=0.25,
    min_score=0.5,
):
    """Detect faces with YuNet and extract 468 Face Mesh landmarks."""

    image_path = Path(image_path).expanduser()

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be between 0 and 1")

    if margin < 0:
        raise ValueError("margin cannot be negative")

    # Load image in BGR format for FaceMesh.
    image = load_image_bgr(image_path)

    # Detect faces using the existing YuNet detector.
    detection = detect_face_region(str(image_path))

    if not detection["face_detected"]:
        return {
            "success": True,
            "face_detected": False,
            "face_count": 0,
            "faces": [],
        }

    bboxes = []
    keypoints = []

    for face in detection["faces"]:
        x, y, width, height = face["box"]

        # YuNet box: x, y, width, height.
        # FaceMesh box: x1, y1, x2, y2.
        bboxes.append(
            np.array(
                [
                    x,
                    y,
                    x + width,
                    y + height,
                ],
                dtype=np.float32,
            )
        )

        points = np.asarray(
            face["landmarks"],
            dtype=np.float32,
        )

        if points.shape != (5, 2):
            raise ValueError(
                f"Expected 5 keypoints, got {points.shape}"
            )

        keypoints.append(points)

    model = get_face_mesh_model()

    landmarks, scores = model.predict(
        image=image,
        bboxes=np.asarray(
            bboxes,
            dtype=np.float32,
        ),
        margin=margin,
        keypoints=np.asarray(
            keypoints,
            dtype=np.float32,
        ),
    )

    results = []

    for index, points in enumerate(landmarks):
        score = float(scores[index])

        results.append({
            "face_index": index,
            "score": score,
            "mesh_detected": score >= min_score,
            "landmark_count": int(points.shape[0]),
            "landmarks": points.tolist(),
        })

    return {
        "success": True,
        "face_detected": len(results) > 0,
        "face_count": len(results),
        "faces": results,
        "image_width": int(image.shape[1]),
        "image_height": int(image.shape[0]),
        "detection_method": detection["detection_method"],
    }
