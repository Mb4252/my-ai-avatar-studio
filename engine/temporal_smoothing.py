import math
from statistics import median


def smooth_mouth_ratios(records, max_gap_seconds=0.41, window_size=3):
    """
    Smooth only manually approved mouth measurements.
    Invalid frames remain present with smoothed_mouth_ratio=None.
    Large time gaps split the sequence into independent segments.
    """

    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd number")

    output = [dict(record) for record in records]
    valid_indices = []

    for i, record in enumerate(output):
        time_value = record.get("time_seconds")
        ratio = record.get("mouth_ratio")

        valid = (
            record.get("tracking_usable") is True
            and isinstance(time_value, (int, float))
            and not isinstance(time_value, bool)
            and math.isfinite(time_value)
            and isinstance(ratio, (int, float))
            and not isinstance(ratio, bool)
            and math.isfinite(ratio)
        )

        record["smoothed_mouth_ratio"] = None

        if valid:
            valid_indices.append(i)

    # Split valid measurements wherever the time gap is too large.
    segments = []
    current = []

    for index in valid_indices:
        if current:
            previous_time = output[current[-1]]["time_seconds"]
            current_time = output[index]["time_seconds"]
            gap = current_time - previous_time

            if gap <= 0 or gap > max_gap_seconds:
                segments.append(current)
                current = []

        current.append(index)

    if current:
        segments.append(current)

    radius = window_size // 2

    for segment in segments:
        values = [
            float(output[index]["mouth_ratio"])
            for index in segment
        ]

        # Short segments do not contain enough context for smoothing.
        if len(values) < window_size:
            for index, value in zip(segment, values):
                output[index]["smoothed_mouth_ratio"] = value
            continue

        for position, index in enumerate(segment):
            # Shift the full window at segment boundaries instead of
            # shrinking it to one or two samples.
            start = max(
                0,
                min(position - radius, len(values) - window_size)
            )
            end = start + window_size

            output[index]["smoothed_mouth_ratio"] = float(
                median(values[start:end])
            )

    return output
