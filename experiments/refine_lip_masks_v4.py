import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(".")
PROFILE = ROOT / "outputs/new_person_calibration/person_calibration_v1.json"
MASKS = ROOT / "outputs/new_person_calibration/masks"
OUT = ROOT / "outputs/new_person_calibration/masks_v4"
PREVIEW = ROOT / "outputs/new_person_calibration/avatar_mask_alignment_v4"

OUT.mkdir(parents=True, exist_ok=True)
PREVIEW.mkdir(parents=True, exist_ok=True)

data = json.loads(PROFILE.read_text(encoding="utf-8"))
avatar = Image.open(data["static_reference"]["image"]).convert("RGB")
landmarks = data["static_reference"]["landmarks"]

outer_ids = [
    61,185,40,39,37,0,267,269,270,409,
    291,375,321,405,314,17,84,181,91,146
]

xs = [landmarks[i][0] for i in outer_ids]
ys = [landmarks[i][1] for i in outer_ids]

cx = (min(xs) + max(xs)) / 2
cy = (min(ys) + max(ys)) / 2
mouth_width = max(xs) - min(xs)

crop_box = (
    max(0, round(cx - 430)),
    max(0, round(cy - 260)),
    min(avatar.width, round(cx + 430)),
    min(avatar.height, round(cy + 260))
)

base = avatar.crop(crop_box).convert("RGBA")
tiles = []

for path in sorted(MASKS.glob("*_v3.png")):
    mask = Image.open(path).convert("L")

    # تضييق القناع 6 بكسلات تقريباً من الحواف
    refined = mask.filter(ImageFilter.MinFilter(13))

    # إزالة البقايا الضعيفة جداً مع الحفاظ على التدرج
    refined = refined.point(lambda v: 0 if v < 24 else v)

    out_path = OUT / path.name.replace("_v3.png", "_v4.png")
    refined.save(out_path)

    bbox = refined.getbbox()
    if not bbox:
        print("تحذير: القناع أصبح فارغاً:", path.name)
        continue

    x0, y0, x1, y1 = bbox
    scale = mouth_width / (x1 - x0)

    resized = refined.resize(
        (round(refined.width * scale), round(refined.height * scale)),
        Image.Resampling.BILINEAR
    )

    left = round(cx - ((x0 + x1) / 2) * scale)
    top = round(cy - ((y0 + y1) / 2) * scale)

    overlay = Image.new("RGBA", resized.size, (255, 0, 0, 0))
    overlay.putalpha(resized.point(lambda v: round(v * 0.48)))

    layer = Image.new("RGBA", avatar.size, (0, 0, 0, 0))
    layer.paste(overlay, (left, top), overlay)

    preview = Image.alpha_composite(base, layer.crop(crop_box))
    draw = ImageDraw.Draw(preview)
    draw.text((12, 12), out_path.stem, fill=(255, 255, 0, 255))

    tile_path = PREVIEW / f"{out_path.stem}_preview.png"
    preview.convert("RGB").save(tile_path, quality=95)
    tiles.append(preview.convert("RGB"))

    print("تم:", out_path.name, "الحجم:", refined.size, "الحدود:", bbox)

if len(tiles) == 6:
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * 2, h * 3), (35, 35, 35))

    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 2) * w, (i // 2) * h))

    sheet_path = PREVIEW / "six_masks_alignment_v4.jpg"
    sheet.save(sheet_path, quality=95)
    print("\nلوحة المعاينة:")
    print(sheet_path)
else:
    print("\nعدد الأقنعة التي تمت معاينتها:", len(tiles))
    print("المطلوب 6 أقنعة.")
