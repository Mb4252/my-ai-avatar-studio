
import wave
import math
import struct
from pathlib import Path

from engine.inputs import inspect_file


def extract_audio_features(audio_path, frame_ms=20):
    """استخراج طاقة الصوت لكل إطار زمني."""

    info = inspect_file(audio_path, "audio")
    path = Path(info["path"])

    if path.suffix.lower() != ".wav":
        raise ValueError("هذه المرحلة تدعم ملفات WAV فقط")

    if frame_ms <= 0:
        raise ValueError("مدة الإطار يجب أن تكون أكبر من صفر")

    with wave.open(str(path), "rb") as audio:
        if audio.getcomptype() != "NONE":
            raise ValueError("الصوت يجب أن يكون PCM غير مضغوط")

        channels = audio.getnchannels()
        sample_rate = audio.getframerate()
        sample_width = audio.getsampwidth()
        frame_count = audio.getnframes()

        if sample_width not in (1, 2, 3, 4):
            raise ValueError("حجم العينة الصوتية غير مدعوم")

        samples_per_frame = max(
            1, int(sample_rate * frame_ms / 1000)
        )

        features = []
        position = 0

        while position < frame_count:
            count = min(
                samples_per_frame,
                frame_count - position
            )

            raw = audio.readframes(count)

            if not raw:
                break

            if sample_width == 1:
                samples = [
                    (value - 128) / 128.0
                    for value in raw
                ]
            elif sample_width == 2:
                values = struct.unpack(
                    "<" + "h" * (len(raw) // 2), raw
                )
                samples = [value / 32768.0 for value in values]
            elif sample_width == 3:
                samples = []

                for i in range(0, len(raw), 3):
                    value = int.from_bytes(
                        raw[i:i + 3], "little", signed=True
                    )
                    samples.append(value / 8388608.0)
            else:
                values = struct.unpack(
                    "<" + "i" * (len(raw) // 4), raw
                )
                samples = [value / 2147483648.0 for value in values]

            if not samples:
                break

            square_sum = sum(value * value for value in samples)
            rms = math.sqrt(square_sum / len(samples))

            features.append({
                "time_seconds": round(position / sample_rate, 3),
                "rms": round(rms, 6),
                "dbfs": round(
                    20 * math.log10(max(rms, 1e-10)), 2
                )
            })

            position += count

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "frame_ms": frame_ms,
        "total_frames": len(features),
        "features": features
    }
