from pathlib import Path
import numpy as np
from PIL import Image


def warp_mouth(image, opening=0.0):
    """
    Experimental geometric mouth opening.
    opening: 0.0 (closed) to 1.0 (maximum test opening).
    """
    opening = float(opening)
    if not 0.0 <= opening <= 1.0:
        raise ValueError("opening must be between 0.0 and 1.0")

    source = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width, _ = source.shape

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    cx = width * 0.5
    cy = height * 0.5

    rx = max(width * 0.43, 1e-6)
    ry = max(height * 0.34, 1e-6)

    nx = (xx - cx) / rx
    ny = (yy - cy) / ry

    radius = nx * nx + ny * ny
    influence = np.clip(1.0 - radius, 0.0, 1.0)
    influence = influence * influence

    displacement = opening * height * 0.16 * influence
    map_y = np.clip(yy - displacement * np.sign(ny), 0.0, height - 1.0)

    y0 = np.floor(map_y).astype(np.int32)
    y1 = np.minimum(y0 + 1, height - 1)
    weight = (map_y - y0)[..., None]

    x_idx = np.arange(width, dtype=np.int32)[None, :]
    result = source * (1.0 - weight) + source[y1, x_idx] * weight

    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8))


def generate_test_frames(image_path, output_dir):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    levels = [0.0, 0.25, 0.50, 0.75, 1.0]

    for index, amount in enumerate(levels):
        frame = warp_mouth(image, amount)
        frame.save(out_dir / f"mouth_{index:02d}.png")

    return len(levels)
