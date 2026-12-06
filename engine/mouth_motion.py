import json
import math
from pathlib import Path


VISEME_OPENING = {
    "open": 1.00,
    "wide": 0.72,
    "rounded": 0.58,
    "contextual": 0.35,
    "tongue": 0.24,
    "labiodental": 0.18,
    "uncertain": 0.22,
    "bilabial_closed": 0.03,
    "unknown": 0.12,
}


def build_motion_curve(events, duration, fps=30,
                       attack=0.07, release=0.11):
    if fps <= 0 or duration <= 0:
        raise ValueError("fps and duration must be positive")

    frame_count = math.ceil(duration * fps)
    raw = []

    for i in range(frame_count):
        frame_start = i / fps
        frame_end = min((i + 1) / fps, duration)
        frame_duration = frame_end - frame_start

        weighted_sum = 0.0
        total_weight = 0.0

        for event in events:
            start = float(event.get("start", 0))
            end = float(event.get("end", start))

            overlap = max(
                0.0,
                min(frame_end, end) - max(frame_start, start)
            )

            if overlap <= 0:
                continue

            name = event.get(
                "target_viseme",
                event.get("viseme", "unknown")
            )

            opening = VISEME_OPENING.get(name, 0.12)
            confidence = float(
                event.get("control_weight",
                          event.get("confidence", 0.5))
            )
            confidence = max(0.0, min(1.0, confidence))

            weight = overlap * confidence
            weighted_sum += opening * weight
            total_weight += weight

        value = (
            weighted_sum / total_weight
            if total_weight > 0 else 0.0
        )
        raw.append(max(0.0, min(1.0, value)))

    # تنعيم زمني تدريجي لمنع القفز بين الإطارات
    smooth = []
    previous = 0.0
    dt = 1.0 / fps

    for target in raw:
        tau = attack if target > previous else release
        coefficient = 1.0 - math.exp(-dt / tau)
        previous += (target - previous) * coefficient
        smooth.append(max(0.0, min(1.0, previous)))

    return [
        {
            "frame": i,
            "time": round(i / fps, 4),
            "opening": round(value, 4),
        }
        for i, value in enumerate(smooth)
    ]


def load_and_build(viseme_path, alignment_path,
                   output_path, seconds=3.0, fps=30):
    viseme_data = json.loads(
        Path(viseme_path).read_text(encoding="utf-8")
    )
    alignment = json.loads(
        Path(alignment_path).read_text(encoding="utf-8")
    )

    events = viseme_data["events"]
    audio_duration = float(
        alignment["audio"]["duration_seconds"]
    )
    duration = min(seconds, audio_duration)

    curve = build_motion_curve(
        events, duration=duration, fps=fps
    )

    result = {
        "version": 1,
        "method": "experimental_smoothed_viseme_control",
        "fps": fps,
        "duration_seconds": duration,
        "audio_duration_seconds": audio_duration,
        "frame_count": len(curve),
        "source_event_count": len(events),
        "quality": "experimental",
        "warning": (
            "Grapheme-based visemes are approximate and do not "
            "guarantee accurate spoken lip synchronization."
        ),
        "frames": curve,
    }

    Path(output_path).write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    values = [item["opening"] for item in curve]
    print("تم إنشاء منحنى الحركة:", output_path)
    print("عدد الإطارات:", len(curve))
    print("معدل الإطارات:", fps)
    print("أقل فتح:", round(min(values), 4))
    print("أكبر فتح:", round(max(values), 4))
    print("متوسط الفتح:", round(sum(values) / len(values), 4))
    print("\nأول 12 إطاراً:")

    for item in curve[:12]:
        print(item)


if __name__ == "__main__":
    load_and_build(
        "outputs/sautna_full_visemes.json",
        "outputs/sautna_full_alignment.json",
        "outputs/mouth_motion_first3s.json",
        seconds=3.0,
        fps=30,
    )
