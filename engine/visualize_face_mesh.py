import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def visualize_face_mesh(
    image_path,
    mesh_path="outputs/face_mesh_test.json",
    output_path="outputs/face_mesh_visualization.jpg",
    point_radius=3,
    draw_indices=False,
):
    image_path = Path(image_path)
    mesh_path = Path(mesh_path)
    output_path = Path(output_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not mesh_path.is_file():
        raise FileNotFoundError(f"Mesh file not found: {mesh_path}")

    with open(mesh_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    image = ImageOps.exif_transpose(
        Image.open(image_path)
    ).convert("RGB")

    draw = ImageDraw.Draw(image)

    for face in data.get("faces", []):
        if not face.get("mesh_detected", True):
            continue

        landmarks = face.get("landmarks", [])

        for index, point in enumerate(landmarks):
            if len(point) < 2:
                continue

            x, y = float(point[0]), float(point[1])

            draw.ellipse(
                (
                    x - point_radius,
                    y - point_radius,
                    x + point_radius,
                    y + point_radius,
                ),
                fill="lime",
                outline="black",
            )

            if draw_indices:
                draw.text(
                    (x + 5, y - 5),
                    str(index),
                    fill="red",
                    stroke_width=1,
                    stroke_fill="white",
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    image.save(output_path, quality=95)

    return str(output_path)


if __name__ == "__main__":
    result = visualize_face_mesh(
        image_path="/storage/emulated/0/DCIM/Camera/IMG20261201193038.jpg"
    )

    print("Visualization saved:", result)
