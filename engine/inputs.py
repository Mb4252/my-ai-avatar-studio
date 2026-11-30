from pathlib import Path

MAX_IMAGE_SIZE = 20 * 1024 * 1024
MAX_AUDIO_SIZE = 100 * 1024 * 1024


def inspect_file(file_path, kind):
    path = Path(file_path).expanduser()

    if not path.exists():
        raise ValueError(f"{kind}: الملف غير موجود")

    if not path.is_file():
        raise ValueError(f"{kind}: المسار ليس ملفاً")

    size = path.stat().st_size

    if size == 0:
        raise ValueError(f"{kind}: الملف فارغ")

    limit = MAX_IMAGE_SIZE if kind == "image" else MAX_AUDIO_SIZE
    if size > limit:
        raise ValueError(f"{kind}: حجم الملف أكبر من الحد المسموح")

    with path.open("rb") as f:
        header = f.read(16)

    if kind == "image":
        valid = (
            header.startswith(b"\xff\xd8\xff")
            or header.startswith(b"\x89PNG\r\n\x1a\n")
            or (
                header.startswith(b"RIFF")
                and header[8:12] == b"WEBP"
            )
        )
    elif kind == "audio":
        valid = (
            header.startswith(b"ID3")
            or header.startswith(b"fLaC")
            or header.startswith(b"OggS")
            or (
                header.startswith(b"RIFF")
                and header[8:12] == b"WAVE"
            )
            or (
                len(header) >= 2
                and header[0] == 0xFF
                and (header[1] & 0xE0) == 0xE0
            )
            or (
                len(header) >= 8
                and header[4:8] == b"ftyp"
            )
        )
    else:
        raise ValueError("نوع الملف غير معروف")

    if not valid:
        raise ValueError(f"{kind}: صيغة الملف غير مدعومة أو غير صحيحة")

    return {
        "path": str(path.resolve()),
        "size_bytes": size,
        "format": kind,
        "valid": True
    }


def validate_request(image_path, audio_path, scene_description, subtitle_text=""):
    if not isinstance(scene_description, str) or not scene_description.strip():
        raise ValueError("يجب كتابة وصف للمشهد والحركة")

    if len(scene_description) > 2000:
        raise ValueError("وصف المشهد طويل جداً")

    if not isinstance(subtitle_text, str) or len(subtitle_text) > 10000:
        raise ValueError("نص الترجمة غير صالح أو طويل جداً")

    return {
        "image": inspect_file(image_path, "image"),
        "audio": inspect_file(audio_path, "audio"),
        "scene_description": scene_description.strip(),
        "subtitle_text": subtitle_text.strip()
    }
