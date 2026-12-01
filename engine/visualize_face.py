import json
from pathlib import Path

from PIL import Image, ImageDraw


def visualize_face(
    image_path="outputs/face_input.png",
    detection_path="outputs/face_detection.json",
    output_path="outputs/face_visualization.jpg"
):
    with open(detection_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    colors = [
        "red",
        "red",
        "yellow",
        "lime",
        "lime"
    ]

    for face in data["faces"]:
        x, y, width, height = face["box"]

        draw.rectangle(
            (x, y, x + width, y + height),
            outline="cyan",
            width=4
        )

        for index, point in enumerate(face["landmarks"]):
            px, py = point
            radius = 7

            draw.ellipse(
                (
                    px - radius,
                    py - radius,
                    px + radius,
                    py + radius
                ),
                fill=colors[index],
                outline="white",
                width=2
            )

            draw.text(
                (px + 9, py - 12),
                str(index + 1),
                fill="white",
                stroke_width=2,
                stroke_fill="black"
            )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95)

    return output_path


if __name__ == "__main__":
    result = visualize_face()
    print("Visualization saved:", result)
