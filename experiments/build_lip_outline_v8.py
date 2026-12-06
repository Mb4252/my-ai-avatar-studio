from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import json

root = Path(".")
d = json.loads(
    (root / "outputs/new_person_calibration/person_calibration_v1.json")
    .read_text(encoding="utf-8")
)

avatar = Image.open(d["static_reference"]["image"]).convert("RGB")
mask_dir = root / "outputs/new_person_calibration/masks_v6"
out = root / "outputs/new_person_calibration/masks_v8_outline"
out.mkdir(parents=True, exist_ok=True)

colors = {
    "upper": (255, 40, 40),
    "lower": (40, 120, 255),
    "opening": (30, 230, 70),
}

times = ["0_5", "2_5", "4_5", "6_5", "8_5", "11_5"]
tiles = []

for tag in times:
    image = avatar.copy().convert("RGBA")
    overlay = Image.new("RGBA", avatar.size, (0, 0, 0, 0))

    for part, color in colors.items():
        p = mask_dir / f"frame_{tag}_{part}_v6.png"
        mask = Image.open(p).convert("L")

        # استخراج حدود القناع فقط بدلاً من تلوين كامل المساحة
        edge = mask.filter(ImageFilter.FIND_EDGES)
        edge = edge.point(lambda v: 255 if v > 35 else 0)

        layer = Image.new("RGBA", avatar.size, color + (0,))
        layer.putalpha(edge)
        overlay.alpha_composite(layer)

    image.alpha_composite(overlay)

    x0, y0, x1, y1 = 850, 1800, 1550, 2400
    tile = image.crop((x0, y0, x1, y1)).convert("RGB")
    ImageDraw.Draw(tile).text(
        (12, 12), f"V8 outline - {tag}", fill="yellow"
    )

    tile.save(out / f"frame_{tag}_outline_v8.jpg", quality=95)
    tiles.append(tile)

w, h = tiles[0].size
sheet = Image.new("RGB", (w * 2, h * 3), (25, 25, 25))

for i, tile in enumerate(tiles):
    sheet.paste(tile, ((i % 2) * w, (i // 2) * h))

path = out / "six_outlines_v8.jpg"
sheet.save(path, quality=95)
print("تم إنشاء:", path)
