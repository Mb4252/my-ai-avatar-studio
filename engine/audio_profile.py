import json
import wave
from pathlib import Path

from engine.audio_features import extract_audio_features
from engine.spectral_features import (
    extract_spectral_features,
    extract_mfcc,
)
from engine.voice_activity import detect_voice_activity


def _nearest_frame(frames, time_seconds, frame_ms):
    """إيجاد أقرب إطار زمني دون اختلاق بيانات."""
    if not frames:
        return None

    step = frame_ms / 1000.0
    index = int(time_seconds / step + 0.5)
    index = max(0, min(index, len(frames) - 1))

    return frames[index]


def build_audio_profile(
    audio_path,
    output_path=None,
    threshold_db=-40.0,
):
    """
    دمج الطاقة والطيف وMFCC وVAD في خط زمني موحد.
    يعتمد MFCC بفاصل 10ms كخط زمني أساسي.
    """

    audio_path = str(Path(audio_path).expanduser())

    # استخراج الخصائص
    energy = extract_audio_features(audio_path)
    spectral = extract_spectral_features(audio_path)
    mfcc = extract_mfcc(audio_path)
    voice = detect_voice_activity(
        audio_path,
        threshold_db=threshold_db,
    )

    energy_frames = energy["features"]
    spectral_frames = spectral["features"]
    mfcc_frames = mfcc["features"]
    voice_segments = voice["segments"]

    if not mfcc_frames:
        raise ValueError("لم يتم استخراج إطارات MFCC")

    # التحقق من توافق التسجيلات
    sample_rates = {
        energy["sample_rate"],
        spectral["sample_rate"],
        mfcc["sample_rate"],
    }

    if len(sample_rates) != 1:
        raise ValueError("معدلات العينات غير متطابقة")

    # قراءة المدة الحقيقية
    with wave.open(audio_path, "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()

    timeline = []
    segment_index = 0

    for frame in mfcc_frames:
        timestamp = frame["time_seconds"]

        # إيجاد أقرب إطار للطاقة
        energy_frame = _nearest_frame(
            energy_frames,
            timestamp,
            energy["frame_ms"],
        )

        # إيجاد أقرب إطار طيفي
        spectral_frame = _nearest_frame(
            spectral_frames,
            timestamp,
            spectral["frame_ms"],
        )

        # تحديد الكلام أو الصمت
        while (
            segment_index < len(voice_segments) - 1
            and timestamp >= voice_segments[segment_index]["end_seconds"]
        ):
            segment_index += 1

        current_segment = None

        if segment_index < len(voice_segments):
            candidate = voice_segments[segment_index]

            if (
                candidate["start_seconds"]
                <= timestamp
                < candidate["end_seconds"]
            ):
                current_segment = candidate

        timeline.append({
            "time_seconds": timestamp,

            "voice": {
                "type": (
                    current_segment["type"]
                    if current_segment else None
                ),
                "is_speech": (
                    current_segment["type"] == "speech"
                    if current_segment else None
                ),
            },

            "energy": {
                "rms": energy_frame["rms"],
                "dbfs": energy_frame["dbfs"],
            } if energy_frame else None,

            "spectral": {
                "centroid_hz": spectral_frame["spectral_centroid_hz"],
                "peak_frequency_hz": spectral_frame["peak_frequency_hz"],
                "energy": spectral_frame["spectral_energy"],
            } if spectral_frame else None,

            "mfcc": frame["mfcc"],
        })

    result = {
        "version": "1.0",
        "method": "unified_audio_timeline",

        "audio": {
            "path": audio_path,
            "duration_seconds": round(duration, 3),
            "sample_rate": mfcc["sample_rate"],
            "channels": mfcc["channels"],
        },

        "configuration": {
            "timeline_source": "mfcc",
            "timeline_step_ms": mfcc["hop_ms"],
            "mfcc_coefficients": mfcc["n_mfcc"],
            "energy_frame_ms": energy["frame_ms"],
            "spectral_frame_ms": spectral["frame_ms"],
            "voice_threshold_db": threshold_db,
        },

        "summary": {
            "timeline_frames": len(timeline),
            "energy_frames": len(energy_frames),
            "spectral_frames": len(spectral_frames),
            "mfcc_frames": len(mfcc_frames),
            "speech_duration_ms": voice["speech_duration_ms"],
            "silence_duration_ms": voice["silence_duration_ms"],
        },

        "voice_segments": voice_segments,
        "timeline": timeline,
    }

    if output_path:
        destination = Path(output_path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        result["output_path"] = str(destination.resolve())

    return result
