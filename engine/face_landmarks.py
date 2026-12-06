
import numpy as np


# MediaPipe Face Mesh: 468 landmarks

LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78,
    191, 80, 81, 82, 13, 312, 311, 310, 415
]

# MediaPipe canonical lip contours (468 landmarks)
LIP_OUTER_UPPER = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291
]

LIP_OUTER_LOWER = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291
]

LIP_INNER_UPPER = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308
]

LIP_INNER_LOWER = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308
]

LIP_OUTER_CONTOUR = (
    LIP_OUTER_UPPER + LIP_OUTER_LOWER[-2:0:-1]
)

LIP_INNER_CONTOUR = (
    LIP_INNER_UPPER + LIP_INNER_LOWER[-2:0:-1]
)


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

# Six-point eye contours for Eye Aspect Ratio.
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Mouth width landmarks.
MOUTH_LEFT_CORNER = 61
MOUTH_RIGHT_CORNER = 291


def _validate_landmarks(landmarks):
    points = np.asarray(landmarks, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(
            "Landmarks must have shape (N, 2) or (N, 3)"
        )

    if len(points) < 468:
        raise ValueError(
            "Expected at least 468 face landmarks"
        )

    if not np.isfinite(points).all():
        raise ValueError(
            "Landmarks contain invalid values"
        )

    return points


def _distance(point_a, point_b):
    return float(
        np.linalg.norm(
            np.asarray(point_a[:2]) -
            np.asarray(point_b[:2])
        )
    )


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
    """
    Estimate inner-lip opening from several vertical landmark pairs.

    The median reduces the effect of a single misplaced landmark.
    The measurement uses vertical separation only.
    """

    points = _validate_landmarks(landmarks)

    # Upper-inner to lower-inner lip landmark pairs in MediaPipe Face Mesh.
    inner_lip_pairs = (
        (13, 14),
        (82, 87),
        (81, 178),
        (80, 88),
        (312, 317),
        (311, 402),
        (310, 318),
    )

    vertical_gaps = np.asarray(
        [
            abs(float(points[upper, 1] - points[lower, 1]))
            for upper, lower in inner_lip_pairs
        ],
        dtype=np.float32,
    )

    return float(np.median(vertical_gaps))


def calculate_mouth_width(landmarks):
    """Calculate horizontal mouth width."""

    points = _validate_landmarks(landmarks)

    return _distance(
        points[MOUTH_LEFT_CORNER],
        points[MOUTH_RIGHT_CORNER]
    )


def calculate_mouth_opening_ratio(landmarks):
    """Calculate mouth aperture relative to mouth width."""

    width = calculate_mouth_width(landmarks)
    aperture = calculate_mouth_aperture(landmarks)

    if width <= 1e-6:
        return 0.0

    return float(aperture / width)


def calculate_eye_aspect_ratio(landmarks, eye_indices):
    """
    Calculate Eye Aspect Ratio (EAR).

    Lower values can indicate a closed or partially closed eye.
    """

    points = _validate_landmarks(landmarks)
    eye = points[eye_indices, :2]

    vertical_1 = np.linalg.norm(
        eye[1] - eye[5]
    )

    vertical_2 = np.linalg.norm(
        eye[2] - eye[4]
    )

    horizontal = np.linalg.norm(
        eye[0] - eye[3]
    )

    if horizontal <= 1e-6:
        return 0.0

    return float(
        (vertical_1 + vertical_2) /
        (2.0 * horizontal)
    )


def calculate_eye_metrics(landmarks):
    """Calculate left, right and average eye aspect ratios."""

    points = _validate_landmarks(landmarks)

    left = calculate_eye_aspect_ratio(
        points,
        LEFT_EYE_EAR
    )

    right = calculate_eye_aspect_ratio(
        points,
        RIGHT_EYE_EAR
    )

    return {
        "left_ear": left,
        "right_ear": right,
        "average_ear": float((left + right) / 2.0)
    }


def calculate_eyebrow_metrics(landmarks):
    """
    Calculate normalized vertical eyebrow-to-eye distances.

    Positive values mean the eyebrow is above the eye.
    """

    points = _validate_landmarks(landmarks)

    left_brow = points[LEFT_EYEBROW, :2]
    right_brow = points[RIGHT_EYEBROW, :2]

    left_eye = points[LEFT_EYE, :2]
    right_eye = points[RIGHT_EYE, :2]

    left_eye_width = _distance(
        points[33],
        points[133]
    )

    right_eye_width = _distance(
        points[362],
        points[263]
    )

    left_gap = (
        float(np.mean(left_eye[:, 1]) -
              np.mean(left_brow[:, 1]))
    )

    right_gap = (
        float(np.mean(right_eye[:, 1]) -
              np.mean(right_brow[:, 1]))
    )

    left_normalized = (
        left_gap / left_eye_width
        if left_eye_width > 1e-6 else 0.0
    )

    right_normalized = (
        right_gap / right_eye_width
        if right_eye_width > 1e-6 else 0.0
    )

    return {
        "left_brow_eye_distance": left_gap,
        "right_brow_eye_distance": right_gap,
        "left_brow_normalized": float(left_normalized),
        "right_brow_normalized": float(right_normalized),
        "average_brow_normalized": float(
            (left_normalized + right_normalized) / 2.0
        )
    }


def analyze_face_features(landmarks):
    """
    Extract facial measurements from 468 Face Mesh landmarks.

    Returns geometric measurements, not emotion classifications.
    """

    points = _validate_landmarks(landmarks)

    mouth_aperture = calculate_mouth_aperture(points)
    mouth_width = calculate_mouth_width(points)

    eye_metrics = calculate_eye_metrics(points)
    eyebrow_metrics = calculate_eyebrow_metrics(points)

    return {
        "landmark_count": int(len(points)),

        "mouth": {
            "aperture": mouth_aperture,
            "width": mouth_width,
            "opening_ratio": (
                mouth_aperture / mouth_width
                if mouth_width > 1e-6 else 0.0
            )
        },

        "eyes": eye_metrics,

        "eyebrows": eyebrow_metrics,

        "lip_landmarks": extract_lip_landmarks(points).tolist()
    }
