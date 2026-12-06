import json
from pathlib import Path
from PIL import Image, ImageDraw



def main():
    ROOT = Path(".")
    SOURCE = Path("/storage/emulated/0/DCIM/Camera/IMG20261202180706.jpg")
    REFERENCE = ROOT / "outputs/avatar_mouth_centered_oval_with_reflection_preview_v1.png"
    MASK = ROOT / "outputs/avatar_mouth_oval_inner_safe_mask.png"
    MOTION = ROOT / "outputs/mouth_motion_first3s.json"
    META = ROOT / "outputs/avatar_mouth_roi_current.json"

    for p in (SOURCE, REFERENCE, MASK, MOTION, META):
        if not p.exists():
            raise FileNotFoundError(f"ملف غير موجود: {p}")

    meta = json.loads(META.read_text(encoding="utf-8"))
    x1, y1, x2, y2 = meta["crop_box"]

    original = Image.open(SOURCE).convert("RGB")
    W, H = 720, 960
    sx, sy = W / original.width, H / original.height
    base = original.resize((W, H), Image.Resampling.LANCZOS)

    box = (
        round(x1 * sx), round(y1 * sy),
        round(x2 * sx), round(y2 * sy)
    )
    size = (box[2] - box[0], box[3] - box[1])

    reference = Image.open(REFERENCE).convert("RGB").resize(
        size, Image.Resampling.LANCZOS
    )
    mask = Image.open(MASK).convert("L").resize(
        size, Image.Resampling.LANCZOS
    )

    frames = json.loads(MOTION.read_text(encoding="utf-8"))["frames"]
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9667]
    strengths = [0.70, 0.85, 1.00]

    for strength in strengths:
        tiles = []

        for t in times:
            item = min(frames, key=lambda f: abs(f["time"] - t))
            opening = max(0.0, min(1.0, float(item["opening"])))

            base_patch = base.crop(box)
            alpha = mask.point(
                lambda v: round(v * min(1.0, opening * strength))
            )
            patch = Image.composite(reference, base_patch, alpha)

            result = base.copy()
            result.paste(patch, (box[0], box[1]))

            thumb = result.resize((288, 384), Image.Resampling.LANCZOS)
            tile = Image.new("RGB", (288, 410), "white")
            tile.paste(thumb, (0, 26))
            ImageDraw.Draw(tile).text(
                (7, 6), f'{item["time"]:.2f}s | {opening:.3f}', fill="black"
            )
            tiles.append(tile)

        montage = Image.new("RGB", (288 * 3, 410 * 3), (225, 225, 225))
        for i, tile in enumerate(tiles):
            montage.paste(tile, ((i % 3) * 288, (i // 3) * 410))

        out = ROOT / f"outputs/mouth_strength_{int(strength*100)}_comparison.jpg"
        montage.save(out, quality=94)
        print("تم:", out)

    print("اكتملت المقارنة دون تغيير القناع أو الصورة الأصلية.")


if __name__ == "__main__":
    main()
