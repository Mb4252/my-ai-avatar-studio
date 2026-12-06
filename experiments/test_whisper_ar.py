import os
import wave
import numpy as np
import sherpa_onnx

MODEL = "models/whisper_arabic_dialectal"
AUDIO = "outputs/aligner_first_sentence.wav"

print("=== WHISPER ARABIC TEST ===")

if not os.path.exists(AUDIO):
    raise FileNotFoundError(AUDIO)

try:
    print("Loading Whisper model...")

    recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=f"{MODEL}/encoder.int8.onnx",
        decoder=f"{MODEL}/decoder.int8.onnx",
        tokens=f"{MODEL}/tokens.txt",
        language="ar",
        task="transcribe",
        num_threads=2,
        decoding_method="greedy_search",
        provider="cpu",
        enable_token_timestamps=False,
        enable_segment_timestamps=True,
    )

    print("MODEL: LOADED")

    with wave.open(AUDIO, "rb") as wav:
        channels = wav.getnchannels()
        rate = wav.getframerate()
        width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())

    if width != 2:
        raise ValueError(f"Expected 16-bit WAV, got {width * 8}-bit")

    samples = np.frombuffer(frames, dtype="<i2")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    samples = samples.astype(np.float32) / 32768.0

    print("Audio:", AUDIO)
    print("Rate:", rate)
    print("Duration:", round(len(samples) / rate, 2))

    if rate != 16000:
        raise ValueError("Audio must be 16000 Hz for this test")

    stream = recognizer.create_stream()
    stream.set_option("max_tokens_per_second", "12")
    stream.accept_waveform(rate, samples)
    recognizer.decode_stream(stream)

    result = stream.result

    print("\n=== RECOGNITION RESULT ===")
    print("TEXT:", result.text)
    print("LANG:", getattr(result, "lang", "N/A"))
    print("TOKENS:", getattr(result, "tokens", []))
    print("TIMESTAMPS:", getattr(result, "timestamps", []))

    if result.text.strip():
        print("\nSUCCESS: WHISPER RECOGNIZED AUDIO")
    else:
        print("\nWARNING: EMPTY TRANSCRIPTION")

except Exception as e:
    print("\nERROR:", repr(e))
    raise
