
import json
from pathlib import Path

from engine.voice_activity import detect_voice_activity


def build_alignment(audio_path, threshold_db=-40.0):
    """إنشاء بيانات توقيت أولية من الصوت."""

    result = detect_voice_activity(
        audio_path,
        threshold_db=threshold_db
    )

    segments = []

    for index, segment in enumerate(result["segments"]):
        segments.append({
            "segment_id": index,
            "type": segment["type"],
            "start": segment["start_seconds"],
            "end": segment["end_seconds"],
            "duration_ms": segment["duration_ms"]
        })

    return {
        "version": "0.1",
        "audio": {
            "duration_ms": result["total_duration_ms"],
            "threshold_db": threshold_db
        },
        "summary": {
            "speech_duration_ms": result["speech_duration_ms"],
            "silence_duration_ms": result["silence_duration_ms"],
            "segments_count": len(segments)
        },
        "segments": segments
    }


def save_alignment(alignment, output_path):
    """حفظ بيانات التوقيت في ملف JSON."""

    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            alignment,
            file,
            ensure_ascii=False,
            indent=2
        )

    return str(path.resolve())
