
from engine.audio_features import extract_audio_features


def detect_voice_activity(
    audio_path,
    threshold_db=-40.0,
    min_speech_ms=100,
    min_silence_ms=200,
    merge_gap_ms=120
):
    """اكتشاف الكلام والصمت مع دمج الفجوات القصيرة."""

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
            "total_duration_ms": 0
        }

    # تحديد حالة كل إطار
    states = [
        frame["dbfs"] >= threshold_db
        for frame in features
    ]

    # دمج الفجوات الصامتة القصيرة بين مقاطع الكلام
    max_gap_frames = merge_gap_ms // frame_ms
    index = 0

    while index < len(states):
        if states[index]:
            index += 1
            continue

        gap_start = index

        while index < len(states) and not states[index]:
            index += 1

        gap_length = index - gap_start

        has_speech_before = gap_start > 0 and states[gap_start - 1]
        has_speech_after = index < len(states) and states[index]

        if (
            has_speech_before
            and has_speech_after
            and gap_length <= max_gap_frames
        ):
            for position in range(gap_start, index):
                states[position] = True

    # إنشاء المقاطع دون إسقاط أي إطار
    segments = []
    start = 0
    current_state = states[0]

    for index in range(1, len(states)):
        if states[index] != current_state:
            duration = (index - start) * frame_ms

            segments.append({
                "type": "speech" if current_state else "silence",
                "start_seconds": round(start * frame_ms / 1000, 3),
                "end_seconds": round(index * frame_ms / 1000, 3),
                "duration_ms": duration
            })

            start = index
            current_state = states[index]

    # إضافة المقطع الأخير
    duration = (len(states) - start) * frame_ms

    segments.append({
        "type": "speech" if current_state else "silence",
        "start_seconds": round(start * frame_ms / 1000, 3),
        "end_seconds": round(len(states) * frame_ms / 1000, 3),
        "duration_ms": duration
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
