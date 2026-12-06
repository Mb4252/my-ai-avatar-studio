from pathlib import Path
import json

root = Path(".")
data = json.loads(
    (root / "outputs/new_person_calibration/person_calibration_v1.json")
    .read_text(encoding="utf-8")
)

landmarks = data["static_reference"]["landmarks"]

outer_ids = [
    61,185,40,39,37,0,267,269,270,409,
    291,375,321,405,314,17,84,181,91,146
]

cx = (min(landmarks[i][0] for i in outer_ids) +
      max(landmarks[i][0] for i in outer_ids)) / 2
cy = (min(landmarks[i][1] for i in outer_ids) +
      max(landmarks[i][1] for i in outer_ids)) / 2
mw = max(landmarks[i][0] for i in outer_ids) - min(
    landmarks[i][0] for i in outer_ids
)

print("STATIC MOUTH")
print(f"center=({cx:.2f}, {cy:.2f})  width={mw:.2f}px")
print(f"outer y-range={min(landmarks[i][1] for i in outer_ids):.2f}"
      f" .. {max(landmarks[i][1] for i in outer_ids):.2f}")

print("\nREFERENCE TEMPLATES")
for t in data["reference_templates"]:
    outer = t["outer_lip_contour"]
    inner = t["inner_mouth_contour"]

    lower_outer = outer[:11]
    lower_inner = inner[:11]

    def pixel_y(points):
        return [cy + p[1] * mw for p in points]

    lo = pixel_y(lower_outer)
    li = pixel_y(lower_inner)

    print(
        f'{t["time_seconds"]:>4}s | '
        f'opening={t["opening_ratio"]:.4f} | '
        f'lower outer y={min(lo):.1f}..{max(lo):.1f} | '
        f'lower inner y={min(li):.1f}..{max(li):.1f} | '
        f'lower band height={max(lo)-min(li):.1f}px'
    )

print("\nتم الفحص فقط؛ لم يتم تعديل أقنعة V6.")
