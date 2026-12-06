import json
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(".")
profile_path = ROOT / "outputs/new_person_calibration/person_calibration_v1.json"
data = json.loads(profile_path.read_text(encoding="utf-8"))

avatar_path = ROOT / data["static_reference"]["image"]
avatar = Image.open(avatar_path).convert("RGB")
W, H = avatar.size

# تحديد مركز الفم من معالم الوجه الأصلية
landmarks = data["static_reference"]["landmarks"]
outer_ids = [61,185,40,39,37,0,267,269,270,409,
             291,375,321,405,314,17,84,181,91,146]

xs = [landmarks[i][0] for i in outer_ids]
ys = [landmarks[i][1] for i in outer_ids]

cx = (min(xs) + max(xs)) / 2
cy = (min(ys) + max(ys)) / 2
mouth_width = max(xs) - min(xs)

OUT = ROOT / "outputs/new_person_calibration/masks_v5"
OUT.mkdir(parents=True, exist_ok=True)

# تكبير مؤقت لتنعيم حدود الأقنعة
S = 3

def map_points(points):
    return [
        (round((cx + x * mouth_width) * S),
         round((cy + y * mouth_width) * S))
        for x, y in points
    ]

def make_mask(points, filename):
    canvas = Image.new("L", (W*S, H*S), 0)
    draw = ImageDraw.Draw(canvas)
    draw.polygon(map_points(points), fill=255)
    mask = canvas.resize((W, H), Image.Resampling.LANCZOS)
    mask.save(OUT / filename)
    return mask

def split_contours(template):
    outer = template["outer_lip_contour"]
    inner = template["inner_mouth_contour"]

    # النصف العلوي والسفلي من كل محيط
    outer_top = outer[:11]
    outer_bottom = outer[10:] + [outer[0]]

    inner_top = inner[:11]
    inner_bottom = inner[10:] + [inner[0]]

    upper_lip = outer_top + list(reversed(inner_top))
    lower_lip = inner_bottom + list(reversed(outer_bottom))
    mouth_opening = inner

    return upper_lip, lower_lip, mouth_opening

# قص منطقة الفم للمعاينة
crop_box = (
    max(0, round(cx - 430)),
    max(0, round(cy - 270)),
    min(W, round(cx + 430)),
    min(H, round(cy + 270))
)
base = avatar.crop(crop_box).convert("RGBA")

tiles = []

for template in data["reference_templates"]:
    t = template["time_seconds"]
    tag = str(t).replace(".", "_")

    upper, lower, opening = split_contours(template)

    upper_mask = make_mask(upper, f"frame_{tag}_upper_v5.png")
    lower_mask = make_mask(lower, f"frame_{tag}_lower_v5.png")
    opening_mask = make_mask(opening, f"frame_{tag}_opening_v5.png")

    # ألوان منفصلة لتسهيل فحص كل منطقة
    layer = Image.new("RGBA", avatar.size, (0, 0, 0, 0))

    def add_color(mask, color):
        colored = Image.new("RGBA", avatar.size, color)
        colored.putalpha(mask.point(lambda v: round(v * 0.48)))
        layer.alpha_composite(colored)

    add_color(upper_mask, (255, 40, 40, 255))
    add_color(lower_mask, (40, 120, 255, 255))
    add_color(opening_mask, (30, 255, 80, 255))

    preview = Image.alpha_composite(base, layer.crop(crop_box))
    draw = ImageDraw.Draw(preview)
    draw.text((12, 12), f"V5 - {t}s | upper red / lower blue / opening green",
              fill=(255, 255, 0, 255))

    preview_path = OUT / f"frame_{tag}_preview.png"
    preview.convert("RGB").save(preview_path, quality=95)
    tiles.append(preview.convert("RGB"))

    print(f"تم إنشاء أقنعة {t} ثانية")

# لوحة المعاينة
if len(tiles) == 6:
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (tw*2, th*3), (30,30,30))

    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 2)*tw, (i // 2)*th))

    sheet_path = OUT / "six_masks_alignment_v5.jpg"
    sheet.save(sheet_path, quality=95)
    print("\nلوحة المعاينة:", sheet_path)
else:
    print("تنبيه: عدد القوالب ليس ستة:", len(tiles))

print("مركز الفم:", round(cx, 2), round(cy, 2))
print("عرض الفم:", round(mouth_width, 2))
print("الأقنعة محفوظة في:", OUT)
