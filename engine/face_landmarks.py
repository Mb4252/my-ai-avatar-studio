import numpy as np

# MediaPipe Face Mesh: 468 landmarks

LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78,
    191, 80, 81, 82, 13, 312, 311, 310, 415
]

LEFT_EYE = [
    33, 246, 161, 160, 159, 158, 157, 173,
    133, 155, 154, 153, 145, 144, 163, 7
]

RIGHT_EYE = [
    362, 398, 384, 385, 386, 387, 388, 466,
    263, 249, 390, 373, 374, 380, 381, 382
]

LEFT_EYEBROW = [
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46
]

RIGHT_EYEBROW = [
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276
]

MOUTH_UPPER_CENTER = 13
MOUTH_LOWER_CENTER = 14


def _validate_landmarks(landmarks):
    points = np.asarray(landmarks, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("Landmarks must have shape (N, 2) or (N, 3)")

    if len(points) < 468:
        raise ValueError("Expected at least 468 face landmarks")

    if not np.isfinite(points).all():
        raise ValueError("Landmarks contain invalid values")

    return points


def extract_lip_landmarks(landmarks):
    points = _validate_landmarks(landmarks)
    return points[LIPS].copy()


def extract_eye_landmarks(landmarks):
    points = _validate_landmarks(landmarks)
    return {
        "left": points[LEFT_EYE].copy(),
        "right": points[RIGHT_EYE].copy()
    }


def extract_eyebrow_landmarks(landmarks):
    points = _validate_landmarks(landmarks)
    return {
        "left": points[LEFT_EYEBROW].copy(),
        "right": points[RIGHT_EYEBROW].copy()
    }


def calculate_mouth_aperture(landmarks):
    points = _validate_landmarks(landmarks)
    upper = points[MOUTH_UPPER_CENTER, :2]
    lower = points[MOUTH_LOWER_CENTER, :2]
    return float(np.linalg.norm(upper - lower))
