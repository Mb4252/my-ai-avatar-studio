
import wave
import numpy as np
from pathlib import Path
from engine.inputs import inspect_file


def _hz_to_mel(frequency):
    """تحويل التردد من Hz إلى Mel."""
    return 2595.0 * np.log10(1.0 + frequency / 700.0)


def _mel_to_hz(mel):
    """تحويل Mel إلى Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(sample_rate, n_fft, n_filters):
    """إنشاء مرشحات Mel باستخدام NumPy."""
    low_mel = _hz_to_mel(0)
    high_mel = _hz_to_mel(sample_rate / 2)

    mel_points = np.linspace(low_mel, high_mel, n_filters + 2)
    hz_points = _mel_to_hz(mel_points)

    bins = np.floor(
        (n_fft + 1) * hz_points / sample_rate
    ).astype(int)

    bins = np.clip(bins, 0, n_fft // 2)

    filters = np.zeros((n_filters, n_fft // 2 + 1),
                       dtype=np.float32)

    for m in range(1, n_filters + 1):
        left = bins[m - 1]
        center = bins[m]
        right = bins[m + 1]

        if center > left:
            for k in range(left, center):
                filters[m - 1, k] = (
                    (k - left) / (center - left)
                )

        if right > center:
            for k in range(center, right):
                filters[m - 1, k] = (
                    (right - k) / (right - center)
                )

    return filters


def _dct_type_2(values, n_coefficients):
    """تنفيذ DCT-II باستخدام NumPy."""
    n_filters = values.shape[1]
    indices = np.arange(n_filters, dtype=np.float32)

    coefficients = np.arange(
        n_coefficients, dtype=np.float32
    )[:, None]

    matrix = np.cos(
        np.pi / n_filters *
        (indices[None, :] + 0.5) *
        coefficients
    )

    result = values @ matrix.T

    result[:, 0] *= np.sqrt(1.0 / n_filters)
    if n_coefficients > 1:
        result[:, 1:] *= np.sqrt(2.0 / n_filters)

    return result


def extract_spectral_features(audio_path, frame_ms=20):
    """استخراج الخصائص الطيفية للصوت لكل إطار زمني."""

    if frame_ms <= 0:
        raise ValueError("مدة الإطار يجب أن تكون أكبر من صفر")

    info = inspect_file(audio_path, "audio")
    path = Path(info["path"])

    if path.suffix.lower() != ".wav":
        raise ValueError("هذه المرحلة تدعم ملفات WAV فقط")

    with wave.open(str(path), "rb") as audio:
        if audio.getcomptype() != "NONE":
            raise ValueError("الصوت يجب أن يكون PCM غير مضغوط")

        channels = audio.getnchannels()
        sample_rate = audio.getframerate()
        sample_width = audio.getsampwidth()

        if sample_width != 2:
            raise ValueError(
                "هذه المرحلة تدعم WAV بصيغة PCM 16-bit فقط"
            )

        raw = audio.readframes(audio.getnframes())

    samples = np.frombuffer(
        raw, dtype="<i2"
    ).astype(np.float32)

    if channels > 1:
        samples = samples.reshape(
            -1, channels
        ).mean(axis=1)

    samples /= 32768.0

    samples_per_frame = max(
        1, int(sample_rate * frame_ms / 1000)
    )

    features = []

    for start in range(0, len(samples), samples_per_frame):
        frame = samples[start:start + samples_per_frame]

        if len(frame) < 2:
            continue

        window = np.hanning(len(frame))
        spectrum = np.abs(np.fft.rfft(frame * window))
        frequencies = np.fft.rfftfreq(
            len(frame), 1 / sample_rate
        )

        total_energy = float(np.sum(spectrum ** 2))

        if total_energy > 0:
            centroid = float(
                np.sum(frequencies * spectrum) /
                max(np.sum(spectrum), 1e-12)
            )
            peak_index = int(np.argmax(spectrum))
            peak_frequency = float(frequencies[peak_index])
        else:
            centroid = 0.0
            peak_frequency = 0.0

        features.append({
            "time_seconds": round(start / sample_rate, 3),
            "spectral_centroid_hz": round(centroid, 2),
            "peak_frequency_hz": round(peak_frequency, 2),
            "spectral_energy": round(total_energy, 6)
        })

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "frame_ms": frame_ms,
        "total_frames": len(features),
        "features": features
    }


def extract_mfcc(
    audio_path,
    frame_ms=25,
    hop_ms=10,
    n_mfcc=24,
    n_filters=40,
    n_fft=1024
):
    """
    استخراج معاملات MFCC باستخدام NumPy فقط.
    يدعم WAV PCM 16-bit.
    """

    if frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("أزمنة الإطار والخطوة يجب أن تكون موجبة")

    if n_mfcc <= 0 or n_filters <= 0:
        raise ValueError("عدد معاملات MFCC والمرشحات يجب أن يكون موجباً")

    if n_mfcc > n_filters:
        raise ValueError("عدد معاملات MFCC يجب ألا يتجاوز عدد المرشحات")

    if n_fft <= 0 or (n_fft & (n_fft - 1)) != 0:
        raise ValueError("n_fft يجب أن يكون قوة للعدد 2")

    info = inspect_file(audio_path, "audio")
    path = Path(info["path"])

    if path.suffix.lower() != ".wav":
        raise ValueError("MFCC يدعم ملفات WAV فقط حالياً")

    with wave.open(str(path), "rb") as audio:
        if audio.getcomptype() != "NONE":
            raise ValueError("الصوت يجب أن يكون PCM غير مضغوط")

        channels = audio.getnchannels()
        sample_rate = audio.getframerate()
        sample_width = audio.getsampwidth()

        if sample_width != 2:
            raise ValueError("MFCC يدعم PCM 16-bit فقط")

        raw = audio.readframes(audio.getnframes())

    samples = np.frombuffer(
        raw, dtype="<i2"
    ).astype(np.float32)

    if channels > 1:
        samples = samples.reshape(
            -1, channels
        ).mean(axis=1)

    samples /= 32768.0

    frame_length = max(
        1, int(sample_rate * frame_ms / 1000)
    )

    hop_length = max(
        1, int(sample_rate * hop_ms / 1000)
    )

    if n_fft < frame_length:
        raise ValueError("n_fft يجب ألا يقل عن طول الإطار")

    if len(samples) == 0:
        raise ValueError("ملف الصوت فارغ")

    # Pre-emphasis
    emphasized = np.empty_like(samples)
    emphasized[0] = samples[0]
    emphasized[1:] = (
        samples[1:] - 0.97 * samples[:-1]
    )

    # تقسيم الصوت إلى إطارات
    starts = list(
        range(0, len(emphasized), hop_length)
    )

    frames = np.zeros(
        (len(starts), frame_length),
        dtype=np.float32
    )

    for index, start in enumerate(starts):
        chunk = emphasized[start:start + frame_length]
        frames[index, :len(chunk)] = chunk

    # نافذة Hamming
    window = np.hamming(frame_length).astype(np.float32)
    frames *= window

    # FFT والطاقة
    spectrum = np.fft.rfft(
        frames, n=n_fft, axis=1
    )

    power_spectrum = (
        np.abs(spectrum) ** 2
    ) / n_fft

    # مرشحات Mel
    filters = _build_mel_filterbank(
        sample_rate, n_fft, n_filters
    )

    mel_energy = power_spectrum @ filters.T

    # Log Mel Energy
    log_mel = np.log(
        np.maximum(mel_energy, 1e-10)
    )

    # DCT للحصول على MFCC
    mfcc = _dct_type_2(
        log_mel, n_mfcc
    )

    # تجهيز النتائج
    result = []

    for index, vector in enumerate(mfcc):
        result.append({
            "time_seconds": round(
                starts[index] / sample_rate, 3
            ),
            "mfcc": [
                round(float(value), 6)
                for value in vector
            ]
        })

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "frame_ms": frame_ms,
        "hop_ms": hop_ms,
        "n_mfcc": n_mfcc,
        "n_filters": n_filters,
        "total_frames": len(result),
        "features": result
    }
