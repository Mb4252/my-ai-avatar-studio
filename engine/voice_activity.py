from engine.audio_features import extract_audio_features


def detect_voice_activity(
    audio_path,
    threshold_db=-40.0,
    min_speech_ms=100,
    min_silence_ms=200,
    merge_gap_ms=120
):
    """اكتشاف الكلام والصمت وتنقية المقاطع القصيرة."""

    if min_speech_ms < 0 or min_silence_ms < 0:
        raise ValueError("المدد لا يمكن أن تكون سالبة")

    if merge_gap_ms < 0:
        raise ValueError("مدة الدمج لا يمكن أن تكون سالبة")

    result = extract_audio_features(audio_path)
    features = result["features"]
    frame_ms = result["frame_ms"]

    if not features:
        return {
            "segments": [],
            "speech_duration_ms": 0,
            "silence_duration_ms": 0,
            "total_duration_ms": 0,
            "threshold_db": threshold_db,
            "merge_gap_ms": merge_gap_ms
        }

    states = [
        frame["dbfs"] >= threshold_db
        for frame in features
    ]

    def get_runs(values):
        runs = []
        start = 0
        current = values[0]

        for i in range(1, len(values)):
            if values[i] != current:
                runs.append((start, i, current))
                start = i
                current = values[i]

        runs.append((start, len(values), current))
        return runs

    # إزالة مقاطع الكلام الأقصر من الحد الأدنى
    for start, end, is_speech in get_runs(states):
        duration_ms = (end - start) * frame_ms

        if is_speech and duration_ms < min_speech_ms:
            for i in range(start, end):
                states[i] = False

    # دمج فترات الصمت القصيرة المحصورة بين مقطعين كلاميين
    silence_limit = max(min_silence_ms, merge_gap_ms)

    for start, end, is_speech in get_runs(states):
        duration_ms = (end - start) * frame_ms

        has_speech_before = start > 0 and states[start - 1]
        has_speech_after = end < len(states) and states[end]

        if (
            not is_speech
            and has_speech_before
            and has_speech_after
            and duration_ms < silence_limit
        ):
            for i in range(start, end):
                states[i] = True

    # إنشاء المقاطع النهائية
    segments = []

    for start, end, is_speech in get_runs(states):
        segments.append({
            "type": "speech" if is_speech else "silence",
            "start_seconds": round(start * frame_ms / 1000, 3),
            "end_seconds": round(end * frame_ms / 1000, 3),
            "duration_ms": (end - start) * frame_ms
        })

    speech_ms = sum(
        s["duration_ms"] for s in segments
        if s["type"] == "speech"
    )

    silence_ms = sum(
        s["duration_ms"] for s in segments
        if s["type"] == "silence"
    )

    return {
        "segments": segments,
        "speech_duration_ms": speech_ms,
        "silence_duration_ms": silence_ms,
        "total_duration_ms": speech_ms + silence_ms,
        "threshold_db": threshold_db,
        "merge_gap_ms": merge_gap_ms
    }
