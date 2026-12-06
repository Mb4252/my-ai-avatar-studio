from pathlib import Path
import json
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(".")
d = json.loads(
    (ROOT / "outputs/new_person_calibration/person_calibration_v1.json")
    .read_text(encoding="utf-8")
)

avatar = Image.open(d["static_reference"]["image"]).convert("RGB")
W, H = avatar.size
landmarks = d["static_reference"]["landmarks"]

ids = [61,185,40,39,37,0,267,269,270,409,
       291,375,321,405,314,17,84,181,91,146]

xs = [landmarks[i][0] for i in ids]
ys = [landmarks[i][1] for i in ids]
cx = (min(xs)+max(xs))/2
cy = (min(ys)+max(ys))/2
mw = max(xs)-min(xs)

OUT = ROOT / "outputs/new_person_calibration/masks_v6"
OUT.mkdir(parents=True, exist_ok=True)

S = 3

def polygon_mask(points, name):
    pts = [(round((cx+x*mw)*S), round((cy+y*mw)*S))
           for x,y in points]
    im = Image.new("L",(W*S,H*S),0)
    ImageDraw.Draw(im).polygon(pts,fill=255)
    result = im.resize((W,H),Image.Resampling.LANCZOS)
    result.save(OUT/name)
    return result

crop = (max(0,round(cx-430)), max(0,round(cy-270)),
        min(W,round(cx+430)), min(H,round(cy+270)))
base = avatar.crop(crop).convert("RGBA")
tiles=[]

for t in d["reference_templates"]:
    sec=t["time_seconds"]
    tag=str(sec).replace(".","_")
    outer=t["outer_lip_contour"]
    inner=t["inner_mouth_contour"]

    # اتجاه الإحداثيات: Y الموجب إلى أسفل الصورة
    lower = outer[:11] + list(reversed(inner[:11]))
    upper = inner[10:] + list(reversed(outer[10:]))

    upper_mask=polygon_mask(upper,f"frame_{tag}_upper_v6.png")
    lower_mask=polygon_mask(lower,f"frame_{tag}_lower_v6.png")
    opening_mask=polygon_mask(inner,f"frame_{tag}_opening_v6.png")

    layer=Image.new("RGBA",(W,H),(0,0,0,0))

    def paint(mask,color):
        colored=Image.new("RGBA",(W,H),color)
        colored.putalpha(mask.point(lambda v:round(v*.42)))
        layer.alpha_composite(colored)

    paint(upper_mask,(255,40,40,255))
    paint(lower_mask,(40,120,255,255))
    paint(opening_mask,(30,255,80,255))

    preview=Image.alpha_composite(base,layer.crop(crop))
    ImageDraw.Draw(preview).text(
        (12,12),f"V6 {sec}s | upper red / lower blue / opening green",
        fill=(255,255,0,255)
    )
    tiles.append(preview.convert("RGB"))
    print("تم:",sec)

w,h=tiles[0].size
sheet=Image.new("RGB",(w*2,h*3),(30,30,30))
for i,tile in enumerate(tiles):
    sheet.paste(tile,((i%2)*w,(i//2)*h))

path=OUT/"six_masks_alignment_v6.jpg"
sheet.save(path,quality=95)
print("\nلوحة المعاينة:",path)
