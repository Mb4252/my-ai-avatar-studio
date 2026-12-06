
"""Arabic grapheme-to-viseme mapping and confidence-aware alignment."""

import json
from pathlib import Path


# Approximate visible mouth shapes for Arabic characters.
# These are visual classes, not phonetic transcriptions.
VISEME_MAP = {
    # Closed lips
    "ب": "bilabial_closed",
    "م": "bilabial_closed",

    # Lower lip touches upper teeth
    "ف": "labiodental",

    # Rounded lips
    "و": "rounded",

    # Open mouth / vowel-like shapes
    "ا": "open",
    "آ": "open",
    "أ": "open",
    "إ": "open",
    "ء": "open",
    "ع": "open",
    "ح": "open",
    "ه": "open",
    "هـ": "open",
    "خ": "open",
    "غ": "open",

    # Spread or slightly wide lips
    "ي": "wide",
    "ى": "wide",
    "ئ": "wide",

    # Tongue/jaw articulation; lip shape is less distinctive
    "ت": "tongue",
    "ث": "tongue",
    "د": "tongue",
    "ذ": "tongue",
    "ر": "tongue",
    "ز": "tongue",
    "س": "tongue",
    "ش": "tongue",
    "ص": "tongue",
    "ض": "tongue",
    "ط": "tongue",
    "ظ": "tongue",
    "ل": "tongue",
    "ن": "tongue",
    "ج": "tongue",
    "ك": "tongue",
    "ق": "tongue",

    # Context-dependent pronunciation
    "ة": "contextual",
    "ؤ": "contextual",
    "ء": "open",
}

VOWEL_MARKS = {
    "َ": "open",
    "ً": "open",
    "ُ": "rounded",
    "ٌ": "rounded",
    "ِ": "wide",
    "ٍ": "wide",
    "ْ": "neutral",
    "ّ": "neutral",
}

SPECIAL_TOKENS = {
    "<pad>", "<s>", "</s>", "<unk>", "|", "-"
}


def load_vocab(vocab_path):
    with open(vocab_path, encoding="utf-8") as file:
        vocab = json.load(file)

    if not isinstance(vocab, dict):
        raise ValueError("Invalid vocabulary format")

    return {
        int(token_id): token
        for token, token_id in vocab.items()
    }


def character_to_viseme(character):
    if character in SPECIAL_TOKENS:
        return "neutral"

    if character in VOWEL_MARKS:
        return VOWEL_MARKS[character]

    return VISEME_MAP.get(character, "unknown")


def build_viseme_sequence(
    alignment,
    vocab,
    min_confidence=0.05,
):
    """
    Convert CTC character alignment into confidence-aware viseme events.

    Low-confidence characters are retained for inspection but receive
    zero control weight, so they should not force mouth movement.
    """

    if not isinstance(alignment, dict):
        raise ValueError("alignment must be a dictionary")

    if not isinstance(vocab, dict):
        raise ValueError("vocab must be a dictionary")

    events = []
    uncertain_count = 0
    unknown_count = 0

    for word_index, word in enumerate(alignment.get("words", [])):
        for char in word.get("characters", []):
            token_id = char.get("token_id")

            try:
                token = vocab.get(int(token_id))
            except (TypeError, ValueError):
                token = None

            if token is None or token in SPECIAL_TOKENS:
                continue

            confidence = char.get("mean_probability", 0.0)

            if not isinstance(confidence, (int, float)):
                confidence = 0.0

            confidence = max(0.0, min(1.0, float(confidence)))

            target_viseme = character_to_viseme(token)

            uncertain = confidence < min_confidence

            if uncertain:
                uncertain_count += 1

            if target_viseme == "unknown":
                unknown_count += 1

            events.append({
                "word_index": word_index,
                "word": word.get("text"),
                "character_index": char.get("index"),
                "character": token,
                "token_id": int(token_id),
                "start": float(char.get("start", 0.0)),
                "end": float(char.get("end", 0.0)),
                "confidence": confidence,
                "target_viseme": target_viseme,
                "viseme": "uncertain" if uncertain else target_viseme,
                "control_weight": 0.0 if uncertain else confidence,
                "uncertain": uncertain,
            })

    events.sort(key=lambda item: (item["start"], item["end"]))

    return {
        "version": 1,
        "method": "arabic_grapheme_viseme_mapping",
        "quality": "experimental",
        "configuration": {
            "min_confidence": float(min_confidence),
            "low_confidence_policy": "zero_control_weight",
        },
        "summary": {
            "event_count": len(events),
            "uncertain_count": uncertain_count,
            "unknown_count": unknown_count,
        },
        "events": events,
    }


def build_viseme_sequence_from_files(
    alignment_path,
    vocab_path,
    min_confidence=0.05,
):
    with open(alignment_path, encoding="utf-8") as file:
        alignment = json.load(file)

    vocab = load_vocab(vocab_path)

    return build_viseme_sequence(
        alignment,
        vocab,
        min_confidence=min_confidence,
    )


def save_viseme_sequence(sequence, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            sequence,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return str(output_path)
