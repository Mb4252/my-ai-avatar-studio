from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(".")
PROFILE = ROOT / "outputs/new_person_calibration/person_calibration_v1.json"
MASK_DIR = ROOT / "outputs/new_person_calibration/masks_v6"
OUT = ROOT / "outputs/new_person_calibration/masks_v7_composite"

import json
data = json.loads(PROFILE.read_text(encoding="utf-8"))

avatar_path = ROOT / data["static_reference"]["image"]
avatar = Image.open(avatar_path).convert("RGB")

OUT.mkdir(parents=True, exist_ok=True)

times = ["0_5", "2_5", "4_5", "6_5", "8_5", "11_5"]

colors = {
    "upper": (255, 35, 35),
    "lower": (35, 100, 255),
    "opening": (30, 255, 70),
}

tiles = []

for tag in times:
    base = avatar.convert("RGBA")
    combined = Image.new("RGBA", avatar.size, (0, 0, 0, 0))

    for part, color in colors.items():
        mask_path = MASK_DIR / f"frame_{tag}_{part}_v6.png"
        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        mask = Image.open(mask_path).convert("L")

        if mask.size != avatar.size:
            raise ValueError(
                f"حجم القناع لا يطابق الصورة: {mask_path.name}"
            )

        overlay = Image.new("RGBA", avatar.size, color + (0,))
        overlay.putalpha(mask.point(lambda v: round(v * 0.38)))
        combined.alpha_composite(overlay)

    preview = Image.alpha_composite(base, combined)

    # قص منطقة الفم فقط لتسهيل الفحص
    x0, y0, x1, y1 = 850, 1800, 1550, 2400
    preview = preview.crop((x0, y0, x1, y1))

    draw = ImageDraw.Draw(preview)
    draw.text((12, 12), f"V7 - frame {tag}", fill=(255, 255, 0, 255))

    path = OUT / f"frame_{tag}_composite_v7.png"
    preview.convert("RGB").save(path, quality=95)
    tiles.append(preview.convert("RGB"))
    print("تم إنشاء:", path)

# لوحة واحدة للحالات الستة
w, h = tiles[0].size
sheet = Image.new("RGB", (w * 2, h * 3), (25, 25, 25))

for i, tile in enumerate(tiles):
    sheet.paste(tile, ((i % 2) * w, (i // 2) * h))

sheet_path = OUT / "six_composites_v7.jpg"
sheet.save(sheet_path, quality=95)

print("\nلوحة المعاينة:", sheet_path)
print("تم الاحتفاظ بكل ملفات V6 دون تعديل.")
