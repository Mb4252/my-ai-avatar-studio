import json
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx


def transcribe_audio_windows(
    audio_path,
    model_dir="models/whisper_arabic_dialectal",
    window_seconds=10,
    max_tokens_per_second=12,
    num_threads=2,
):
    audio_path = Path(audio_path).expanduser()
    model_dir = Path(model_dir).expanduser()

    encoder = model_dir / "encoder.int8.onnx"
    decoder = model_dir / "decoder.int8.onnx"
    tokens = model_dir / "tokens.txt"

    for path in (audio_path, encoder, decoder, tokens):
        if not path.is_file():
            raise FileNotFoundError(f"الملف غير موجود: {path}")

    with wave.open(str(audio_path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("الصوت يجب أن يكون WAV بصيغة PCM 16-bit.")

        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        frame_count = wav.getnframes()
        raw = wav.readframes(frame_count)

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(encoder),
        decoder=str(decoder),
        tokens=str(tokens),
        language="ar",
        task="transcribe",
        num_threads=num_threads,
        provider="cpu",
        enable_segment_timestamps=True,
    )

    window_size = max(1, int(window_seconds * sample_rate))
    windows = []

    for window_index, start_sample in enumerate(range(0, len(samples), window_size)):
        end_sample = min(start_sample + window_size, len(samples))
        chunk = samples[start_sample:end_sample]

        if len(chunk) == 0:
            continue

        stream = recognizer.create_stream()
        stream.set_option(
            "max_tokens_per_second",
            str(max_tokens_per_second),
        )
        stream.accept_waveform(sample_rate, chunk)
        recognizer.decode_stream(stream)
        result = stream.result

        window_start = start_sample / sample_rate
        window_end = end_sample / sample_rate

        segments = []
        timestamps = getattr(result, "segment_timestamps", []) or []
        durations = getattr(result, "segment_durations", []) or []
        texts = getattr(result, "segment_texts", []) or []

        for index, text in enumerate(texts):
            relative_start = float(timestamps[index]) if index < len(timestamps) else 0.0
            duration = float(durations[index]) if index < len(durations) else None

            segments.append({
                "text": text,
                "start": round(window_start + relative_start, 3),
                "end": (
                    round(window_start + relative_start + duration, 3)
                    if duration is not None else None
                ),
                "timing_quality": "segment"
            })

        if len(segments) == 1:
            segments[0]["timing_quality"] = "window_coarse"

        windows.append({
            "window_id": window_index,
            "start": round(window_start, 3),
            "end": round(window_end, 3),
            "text": result.text,
            "segments": segments,
        })

    return {
        "version": "0.1",
        "method": "sherpa_onnx_whisper",
        "language": "ar",
        "audio": {
            "path": str(audio_path.resolve()),
            "sample_rate": sample_rate,
            "channels": channels,
            "duration_seconds": round(len(samples) / sample_rate, 3),
        },
        "settings": {
            "window_seconds": window_seconds,
            "max_tokens_per_second": max_tokens_per_second,
            "num_threads": num_threads,
        },
        "timing_note": (
            "توقيت المقاطع قد يكون خشناً. لا تتوفر هنا أزمنة دقيقة لكل كلمة."
        ),
        "windows": windows,
    }


def save_whisper_alignment(result, output_path):
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    return str(output_path.resolve())
