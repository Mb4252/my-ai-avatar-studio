import json
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(".")
d = json.loads(
    (root / "outputs/new_person_calibration/person_calibration_v1.json")
    .read_text(encoding="utf-8")
)

image = Image.open(d["static_reference"]["image"]).convert("RGB")
lm = d["static_reference"]["landmarks"]

outer = [61,185,40,39,37,0,267,269,270,409,
         291,375,321,405,314,17,84,181,91,146]
inner = [78,191,80,81,82,13,312,311,310,415,
         308,324,318,402,317,14,87,178,88,95]

cx = sum(lm[i][0] for i in outer) / len(outer)
cy = sum(lm[i][1] for i in outer) / len(outer)

crop = image.crop((
    max(0, int(cx-430)),
    max(0, int(cy-270)),
    min(image.width, int(cx+430)),
    min(image.height, int(cy+270))
))

draw = ImageDraw.Draw(crop)

def draw_points(indices, color):
    pts = [(lm[i][0]-max(0,int(cx-430)),
            lm[i][1]-max(0,int(cy-270))) for i in indices]
    draw.line(pts+[pts[0]], fill=color, width=3)
    for idx,(x,y) in zip(indices,pts):
        r=5
        draw.ellipse((x-r,y-r,x+r,y+r),fill=color)
        draw.text((x+6,y-12),str(idx),fill=color)

draw_points(outer,(255,60,60))
draw_points(inner,(50,255,100))

out = root / "outputs/new_person_calibration/static_test/original_lip_landmarks.jpg"
out.parent.mkdir(parents=True,exist_ok=True)
crop.save(out,quality=96)
print("تم إنشاء:",out)
