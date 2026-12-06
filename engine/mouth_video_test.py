import json
import shutil
import subprocess
from pathlib import Path
from PIL import Image



def main():
    ROOT = Path(".")
    SOURCE = Path("/storage/emulated/0/DCIM/Camera/IMG20261202180706.jpg")
    AUDIO = Path("/storage/emulated/0/Download/sautna.wav")
    REFERENCE = ROOT / "outputs/avatar_mouth_centered_oval_with_reflection_preview_v1.png"
    MASK = ROOT / "outputs/avatar_mouth_oval_inner_safe_mask.png"
    MOTION = ROOT / "outputs/mouth_motion_first3s.json"
    META = ROOT / "outputs/avatar_mouth_roi_current.json"

    OUT_DIR = ROOT / "outputs/mouth_video_test_frames"
    OUT_VIDEO = ROOT / "outputs/avatar_motion_test_3s.mp4"

    for p in (SOURCE, AUDIO, REFERENCE, MASK, MOTION, META):
        if not p.exists():
            raise FileNotFoundError(f"ملف مطلوب غير موجود: {p}")

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg غير موجود في PATH")

    meta = json.loads(META.read_text(encoding="utf-8"))
    x1, y1, x2, y2 = meta["crop_box"]

    original = Image.open(SOURCE).convert("RGB")
    if original.size != (2448, 3264):
        raise ValueError(f"أبعاد الصورة غير متوقعة: {original.size}")

    # صورة المعاينة المصغرة
    W, H = 720, 960
    sx, sy = W / original.width, H / original.height
    base = original.resize((W, H), Image.Resampling.LANCZOS)

    # إحداثيات منطقة الفم بعد تصغير الصورة
    box = (
        round(x1 * sx),
        round(y1 * sy),
        round(x2 * sx),
        round(y2 * sy),
    )
    patch_size = (box[2] - box[0], box[3] - box[1])

    reference = Image.open(REFERENCE).convert("RGB").resize(
        patch_size, Image.Resampling.LANCZOS
    )
    mask = Image.open(MASK).convert("L").resize(
        patch_size, Image.Resampling.LANCZOS
    )

    motion = json.loads(MOTION.read_text(encoding="utf-8"))
    frames = motion["frames"]

    if len(frames) != 90:
        raise ValueError(f"المتوقع 90 إطاراً، الموجود {len(frames)}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    for item in frames:
        opening = max(0.0, min(1.0, float(item["opening"])))
        strength = opening * 1.00

        base_patch = base.crop(box)
        alpha = mask.point(lambda v: round(v * strength))
        composed_patch = Image.composite(reference, base_patch, alpha)

        frame = base.copy()
        frame.paste(composed_patch, (box[0], box[1]))

        name = OUT_DIR / f"frame_{item['frame']:04d}.jpg"
        frame.save(name, quality=92, optimize=True)

    print("تم إنشاء الإطارات:", len(frames))
    print("أبعاد الإطار:", (W, H))
    print("مجلد الإطارات:", OUT_DIR)


if __name__ == "__main__":
    main()
