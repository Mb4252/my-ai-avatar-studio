
import wave
import struct
from pathlib import Path

from engine.inputs import inspect_file


def get_image_info(image_path):
    """قراءة الأبعاد الأساسية لصورة JPEG أو PNG."""

    info = inspect_file(image_path, "image")
    path = Path(info["path"])

    with path.open("rb") as file:
        header = file.read(32)

    width = None
    height = None

    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        width, height = struct.unpack(">II", header[16:24])

    elif header.startswith(b"\xff\xd8\xff"):
        width, height = _jpeg_dimensions(path)

    return {
        "path": str(path),
        "size_bytes": info["size_bytes"],
        "format": "PNG" if header.startswith(b"\x89PNG") else "JPEG",
        "width": width,
        "height": height,
        "dimensions_detected": width is not None and height is not None
    }


def _jpeg_dimensions(path):
    """استخراج أبعاد صورة JPEG من علامات الملف."""

    with path.open("rb") as file:
        file.read(2)

        while True:
            marker_start = file.read(1)

            if not marker_start:
                break

            if marker_start != b"\xff":
                continue

            marker = file.read(1)

            if not marker:
                break

            if marker in (
                b"\xc0", b"\xc1", b"\xc2",
                b"\xc3", b"\xc5", b"\xc6",
                b"\xc7", b"\xc9", b"\xca",
                b"\xcb", b"\xcd", b"\xce", b"\xcf"
            ):
                length_data = file.read(2)

                if len(length_data) != 2:
                    break

                file.read(1)
                dimensions = file.read(4)

                if len(dimensions) != 4:
                    break

                height, width = struct.unpack(">HH", dimensions)
                return width, height

            elif marker in (b"\xd8", b"\xd9"):
                continue

            else:
                length_data = file.read(2)

                if len(length_data) != 2:
                    break

                length = struct.unpack(">H", length_data)[0]

                if length < 2:
                    break

                file.seek(length - 2, 1)

    return None, None


def get_audio_info(audio_path):
    """قراءة معلومات ملفات WAV."""

    info = inspect_file(audio_path, "audio")
    path = Path(info["path"])

    result = {
        "path": str(path),
        "size_bytes": info["size_bytes"],
        "format": path.suffix.lower().replace(".", ""),
        "duration_seconds": None,
        "sample_rate": None,
        "channels": None,
        "is_pcm_wav": False
    }

    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as audio:
                result.update({
                    "duration_seconds": round(
                        audio.getnframes() / audio.getframerate(), 3
                    ),
                    "sample_rate": audio.getframerate(),
                    "channels": audio.getnchannels(),
                    "is_pcm_wav": audio.getcomptype() == "NONE"
                })
        except (wave.Error, EOFError, ZeroDivisionError) as error:
            result["wav_error"] = str(error)

    return result
