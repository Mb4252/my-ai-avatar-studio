import json
import wave
import unicodedata
from pathlib import Path

import numpy as np
import onnxruntime as ort


DEFAULT_MODEL_DIR = Path("models/arabic_forced_aligner")
FRAME_SAMPLES = 320


def _load_vocab(model_dir):
    path = model_dir / "vocab.json"

    with path.open("r", encoding="utf-8") as file:
        vocab = json.load(file)

    if not isinstance(vocab, dict):
        raise ValueError("ملف vocab.json غير صالح.")

    return vocab


def _read_audio(audio_path, max_audio_seconds):
    audio_path = Path(audio_path).expanduser()

    if not audio_path.is_file():
        raise FileNotFoundError(f"ملف الصوت غير موجود: {audio_path}")

    with wave.open(str(audio_path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("الصوت يجب أن يكون WAV بصيغة PCM 16-bit.")

        if wav.getnchannels() != 1:
            raise ValueError("الصوت يجب أن يكون أحادي القناة (Mono).")

        sample_rate = wav.getframerate()

        if sample_rate != 16000:
            raise ValueError("يجب تحويل الصوت إلى 16000 Hz قبل المحاذاة.")

        frame_count = wav.getnframes()
        duration = frame_count / sample_rate

        if duration > max_audio_seconds:
            raise ValueError(
                f"مدة المقطع {duration:.2f} ثانية. "
                f"الحد الحالي {max_audio_seconds} ثوانٍ."
            )

        if duration < 0.1:
            raise ValueError("مقطع الصوت قصير جداً.")

        raw = wav.readframes(frame_count)

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    samples /= 32768.0

    return samples, duration


def _prepare_text(text, vocab):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("يجب إدخال نص عربي معروف.")

    normalized = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in text.strip()
    )
    normalized = " ".join(normalized.split())
    labels = []

    for char in normalized:
        if char.isspace():
            token = "|"
        else:
            token = char

        if token not in vocab:
            raise ValueError(
                f"الحرف {repr(char)} غير موجود في مفردات النموذج. "
                "لم يتم تغييره تلقائياً."
            )

        token_id = int(vocab[token])

        if token_id == 0:
            raise ValueError("رمز النص لا يمكن أن يكون رمز الفراغ CTC.")

        labels.append(token_id)

    return normalized, labels


def _log_softmax(logits):
    logits = logits.astype(np.float32)
    maximum = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - maximum
    return shifted - np.log(
        np.sum(np.exp(shifted), axis=-1, keepdims=True)
    )


def _viterbi_align(log_probs, labels, blank_id=0):
    time_steps, vocab_size = log_probs.shape

    if not labels:
        raise ValueError("النص لا يحتوي على حروف للمحاذاة.")

    if max(labels) >= vocab_size:
        raise ValueError("يوجد رمز نصي خارج حجم مفردات النموذج.")

    states = [blank_id]

    for label in labels:
        states.extend([label, blank_id])

    state_count = len(states)

    if time_steps < len(labels):
        raise ValueError(
            "عدد إطارات الصوت أقل من عدد حروف النص؛ "
            "استخدم مقطعاً أطول أو نصاً أقصر."
        )

    previous = np.full(state_count, -np.inf, dtype=np.float32)
    back = np.zeros((time_steps, state_count), dtype=np.int32)

    previous[0] = log_probs[0, blank_id]
    previous[1] = log_probs[0, states[1]]

    for t in range(1, time_steps):
        current = np.full(state_count, -np.inf, dtype=np.float32)

        for s, token_id in enumerate(states):
            best_score = previous[s]
            best_state = s

            if s >= 1 and previous[s - 1] > best_score:
                best_score = previous[s - 1]
                best_state = s - 1

            if (
                s >= 2
                and token_id != blank_id
                and token_id != states[s - 2]
                and previous[s - 2] > best_score
            ):
                best_score = previous[s - 2]
                best_state = s - 2

            current[s] = best_score + log_probs[t, token_id]
            back[t, s] = best_state

        previous = current

    final_state = state_count - 1

    if previous[-2] > previous[-1]:
        final_state -= 1

    if not np.isfinite(previous[final_state]):
        raise ValueError("تعذر إيجاد مسار محاذاة صالح.")

    path = np.zeros(time_steps, dtype=np.int32)
    state = final_state

    for t in range(time_steps - 1, -1, -1):
        path[t] = state

        if t > 0:
            state = int(back[t, state])

    return path, states


def _build_spans(path, states, labels, frame_seconds, log_probs):
    characters = []

    for label_index, label in enumerate(labels):
        state_index = 2 * label_index + 1
        frames = np.flatnonzero(path == state_index)

        if len(frames) == 0:
            raise ValueError(
                f"لم يتمكن النموذج من تحديد إطار للحرف رقم {label_index}."
            )

        start = int(frames[0])
        end = int(frames[-1]) + 1

        characters.append({
            "index": label_index,
            "start": round(start * frame_seconds, 3),
            "end": round(end * frame_seconds, 3),
            "duration": round((end - start) * frame_seconds, 3),
            "token_id": int(label),
            "mean_probability": round(
                float(np.mean(np.exp(log_probs[frames, label]))), 4
            ),
            "min_probability": round(
                float(np.min(np.exp(log_probs[frames, label]))), 4
            ),
        })

    return characters


def _group_words(text, characters):
    words = []
    current_chars = []
    current_spans = []

    char_index = 0

    for char in text:
        if char.isspace():
            if current_chars:
                words.append(_make_word(current_chars, current_spans))
                current_chars = []
                current_spans = []
            char_index += 1
            continue

        current_chars.append(char)
        current_spans.append(characters[char_index])
        char_index += 1

    if current_chars:
        words.append(_make_word(current_chars, current_spans))

    return words


def _make_word(chars, spans):
    return {
        "text": "".join(chars),
        "start": min(item["start"] for item in spans),
        "end": max(item["end"] for item in spans),
        "duration": round(
            max(item["end"] for item in spans)
            - min(item["start"] for item in spans),
            3,
        ),
        "characters": spans,
    }


def align_arabic_text(
    audio_path,
    text,
    model_dir=DEFAULT_MODEL_DIR,
    max_audio_seconds=5,
    num_threads=1,
):
    model_dir = Path(model_dir).expanduser()
    model_path = model_dir / "model.int8.onnx"

    if not model_path.is_file():
        raise FileNotFoundError(f"نموذج المحاذاة غير موجود: {model_path}")

    vocab = _load_vocab(model_dir)
    normalized_text, labels = _prepare_text(text, vocab)

    samples, duration = _read_audio(audio_path, max_audio_seconds)

    mean = float(np.mean(samples))
    std = float(np.std(samples))

    if std < 1e-6:
        raise ValueError("الصوت صامت أو لا يحتوي على إشارة كافية.")

    samples = (samples - mean) / std
    samples = samples.astype(np.float32).reshape(1, -1)

    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    logits = session.run(
        [output_name],
        {input_name: samples},
    )[0][0]

    log_probs = _log_softmax(logits)

    path, states = _viterbi_align(
        log_probs,
        labels,
        blank_id=0,
    )

    frame_seconds = FRAME_SAMPLES / 16000.0

    character_spans = _build_spans(
        path,
        states,
        labels,
        frame_seconds,
        log_probs,
    )

    words = _group_words(normalized_text, character_spans)

    return {
        "version": "0.1",
        "method": "parseh_arabic_ctc_viterbi",
        "language": "ar",
        "text": text.strip(),
        "audio": {
            "path": str(Path(audio_path).expanduser().resolve()),
            "sample_rate": 16000,
            "duration_seconds": round(duration, 3),
        },
        "timing": {
            "frame_seconds": frame_seconds,
            "quality": "experimental",
            "note": (
                "التوقيتات ناتجة عن محاذاة CTC إجبارية، "
                "وليست ضماناً لدقة حدود النطق الفعلية."
            ),
        },
        "characters": character_spans,
        "words": words,
    }


def save_arabic_alignment(result, output_path):
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    return str(output_path.resolve())
