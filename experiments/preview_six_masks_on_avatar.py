from pathlib import Path
from PIL import Image, ImageDraw
import json

ROOT = Path(".")
OUT = ROOT / "outputs/new_person_calibration/avatar_mask_alignment"
OUT.mkdir(parents=True, exist_ok=True)

data = json.loads(
    (ROOT / "outputs/new_person_calibration/person_calibration_v1.json")
    .read_text(encoding="utf-8")
)

avatar_path = ROOT / data["static_reference"]["image"]
avatar = Image.open(avatar_path).convert("RGB")

landmarks = data["static_reference"]["landmarks"]

# حدود الشفتين الخارجية في الصورة الأساسية
outer_ids = [61,185,40,39,37,0,267,269,270,409,
             291,375,321,405,314,17,84,181,91,146]

xs = [landmarks[i][0] for i in outer_ids]
ys = [landmarks[i][1] for i in outer_ids]

target_cx = (min(xs) + max(xs)) / 2
target_cy = (min(ys) + max(ys)) / 2
target_width = max(xs) - min(xs)

print("مركز الفم:", round(target_cx, 2), round(target_cy, 2))
print("عرض الفم:", round(target_width, 2))

mask_paths = sorted(
    (ROOT / "outputs/new_person_calibration/masks").glob("*_v3.png")
)

tiles = []

for mask_path in mask_paths:
    mask = Image.open(mask_path).convert("L")
    bbox = mask.getbbox()

    if not bbox:
        print("قناع فارغ:", mask_path.name)
        continue

    x0, y0, x1, y1 = bbox
    mask_width = x1 - x0

    # تكبير القناع اعتماداً على عرض الفم المقاس من المعالم
    scale = target_width / mask_width
    new_size = (
        round(mask.width * scale),
        round(mask.height * scale)
    )

    resized = mask.resize(new_size, Image.Resampling.BILINEAR)

    # محاذاة مركز حدود القناع مع مركز الفم في الصورة الأساسية
    mask_cx = (x0 + x1) / 2
    mask_cy = (y0 + y1) / 2

    left = round(target_cx - mask_cx * scale)
    top = round(target_cy - mask_cy * scale)

    # قص منطقة الفم للمعاينة فقط
    crop_box = (
        max(0, round(target_cx - 430)),
        max(0, round(target_cy - 260)),
        min(avatar.width, round(target_cx + 430)),
        min(avatar.height, round(target_cy + 260))
    )

    base = avatar.crop(crop_box).convert("RGBA")

    # تحويل القناع إلى طبقة حمراء شفافة
    overlay = Image.new("RGBA", resized.size, (255, 0, 0, 0))
    alpha = resized.point(lambda v: round(v * 0.48))
    overlay.putalpha(alpha)

    # لصق الطبقة في موضعها المحسوب
    layer = Image.new("RGBA", avatar.size, (0, 0, 0, 0))
    layer.paste(overlay, (left, top), overlay)

    layer_crop = layer.crop(crop_box)
    preview = Image.alpha_composite(base, layer_crop)

    draw = ImageDraw.Draw(preview)
    draw.text((12, 12), mask_path.stem, fill=(255, 255, 0, 255))

    output = OUT / f"{mask_path.stem}_alignment.png"
    preview.convert("RGB").save(output, quality=95)
    tiles.append((output, preview.convert("RGB")))

    print(mask_path.name, "scale:", round(scale, 3), "->", output)

if tiles:
    tile_w, tile_h = tiles[0][1].size
    sheet = Image.new("RGB", (tile_w * 2, tile_h * 3), (35, 35, 35))

    for i, (_, image) in enumerate(tiles[:6]):
        sheet.paste(image, ((i % 2) * tile_w, (i // 2) * tile_h))

    sheet.save(OUT / "six_masks_alignment_contact_sheet.jpg", quality=95)
    print("\nتم إنشاء لوحة المعاينة:")
    print(OUT / "six_masks_alignment_contact_sheet.jpg")
