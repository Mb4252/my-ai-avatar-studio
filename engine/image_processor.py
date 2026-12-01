
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

from engine.inputs import inspect_file


MAX_IMAGE_DIMENSION = 1024


def prepare_image(image_path, output_path=None, max_dimension=1024):
    """
    فحص الصورة وتصحيح اتجاهها وتجهيز نسخة RGB
    مع الحفاظ على أبعادها النسبية.
    """

    info = inspect_file(image_path, "image")
    source = Path(info["path"])

    if max_dimension < 64 or max_dimension > 4096:
        raise ValueError("حجم الصورة المطلوب غير مناسب")

    try:
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original)
            image = image.convert("RGB")

            original_width, original_height = image.size

            image.thumbnail(
                (max_dimension, max_dimension),
                Image.Resampling.LANCZOS
            )

            image_array = np.asarray(image, dtype=np.uint8)

            result = {
                "width": image.width,
                "height": image.height,
                "original_width": original_width,
                "original_height": original_height,
                "channels": 3,
                "format": "RGB",
                "valid": True
            }

            if output_path:
                destination = Path(output_path).expanduser()
                destination.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                image.save(destination, format="PNG")
                result["output_path"] = str(
                    destination.resolve()
                )

            return result

    except Exception as error:
        raise ValueError(
            f"تعذر تجهيز الصورة: {error}"
        ) from error


def load_image_array(image_path, max_dimension=1024):
    """تحميل الصورة كمصفوفة RGB."""

    info = prepare_image(
        image_path,
        max_dimension=max_dimension
    )

    path = Path(info["output_path"]) if "output_path" in info else Path(
        inspect_file(image_path, "image")["path"]
    )

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail(
            (max_dimension, max_dimension),
            Image.Resampling.LANCZOS
        )

        return np.asarray(image, dtype=np.uint8)
