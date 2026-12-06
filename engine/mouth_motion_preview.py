import json
from pathlib import Path
from PIL import Image, ImageDraw



def main():
    ROOT = Path(".")
    SOURCE = Path("/storage/emulated/0/DCIM/Camera/IMG20261202180706.jpg")
    REFERENCE = ROOT / "outputs/avatar_mouth_centered_oval_with_reflection_preview_v1.png"
    MASK = ROOT / "outputs/avatar_mouth_oval_inner_safe_mask.png"
    MOTION = ROOT / "outputs/mouth_motion_first3s.json"

    OUT = ROOT / "outputs/mouth_motion_preview_montage.png"

    for p in (SOURCE, REFERENCE, MASK, MOTION):
        if not p.exists():
            raise FileNotFoundError(f"الملف غير موجود: {p}")

    meta = json.loads(
        (ROOT / "outputs/avatar_mouth_roi_current.json").read_text(encoding="utf-8")
    )
    x1, y1, x2, y2 = meta["crop_box"]

    original = Image.open(SOURCE).convert("RGB")
    reference = Image.open(REFERENCE).convert("RGB")
    mask = Image.open(MASK).convert("L")

    crop_size = (x2 - x1, y2 - y1)

    if original.size != (2448, 3264):
        raise ValueError(f"أبعاد الصورة غير متوقعة: {original.size}")

    # توحيد المرجع والقناع مع حجم منطقة الفم الأصلية
    reference = reference.resize(crop_size, Image.Resampling.LANCZOS)
    mask = mask.resize(crop_size, Image.Resampling.LANCZOS)

    motion = json.loads(MOTION.read_text(encoding="utf-8"))
    frames = motion["frames"]

    # لحظات موزعة على الثواني الثلاث
    sample_times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9667]

    tiles = []

    for t in sample_times:
        frame = min(frames, key=lambda f: abs(f["time"] - t))
        opening = max(0.0, min(1.0, float(frame["opening"])))

        base = original.crop((x1, y1, x2, y2))

        # قوة MEDIUM السابقة 0.70، مضروبة في قيمة الحركة الزمنية
        alpha = mask.point(lambda v: round(v * opening * 0.70))

        patch = Image.composite(reference, base, alpha)

        result = original.copy()
        result.paste(patch, (x1, y1))

        # تصغير الصورة الكاملة للوحة المعاينة
        thumb = result.resize((408, 544), Image.Resampling.LANCZOS)

        tile = Image.new("RGB", (408, 574), "white")
        tile.paste(thumb, (0, 30))
        draw = ImageDraw.Draw(tile)
        draw.text((10, 8), f"Time: {frame['time']:.2f}s | Opening: {opening:.3f}", fill="black")
        tiles.append(tile)

    # ترتيب الصور في لوحة 3 أعمدة
    montage = Image.new("RGB", (408 * 3, 574 * 3), (225, 225, 225))

    for i, tile in enumerate(tiles):
        montage.paste(tile, ((i % 3) * 408, (i // 3) * 574))

    montage.save(OUT, quality=95)

    print("تم إنشاء المعاينة:", OUT)
    print("أبعاد لوحة المعاينة:", montage.size)
    print("عدد اللحظات:", len(tiles))
    print("قوة MEDIUM:", 0.70)
    print("أقصى قوة فعلية في العينات:",
          round(max(float(min(frames, key=lambda f: abs(f["time"]-t))["opening"]) * 0.70
                    for t in sample_times), 4))


if __name__ == "__main__":
    main()
