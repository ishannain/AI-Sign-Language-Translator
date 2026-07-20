GESTURE_TRANSLATIONS = {
    ("Hi, Hello!",): "Hello!",
    ("Hi, Hello!", "You"): "Hello, how are you?",
    ("You", "Ok hand"): "Are you okay?",
    ("You", "Thumbs up"): "You are doing great!",
    ("Thumbs up",): "Good job!",
    ("Thumbs down",): "That's not good.",
    ("Ok hand",): "Okay!",
    ("Victory",): "I did it!",
    ("You", "Victory"): "You did it!",
    ("Pointing left",): "Over there.",
    ("Pointing right",): "Over there.",
}


def translate_gesture_sequence(gesture_sequence):
    sequence_key = tuple(gesture_sequence)

    fallback_text = " ".join(gesture_sequence)

    translated_sentence = GESTURE_TRANSLATIONS.get(
        sequence_key,
        fallback_text
    )

    return translated_sentence


if __name__ == "__main__":
    test_sequences = [
        ["Hi, Hello!", "You"],
        ["Thumbs up"],
        ["You", "Ok hand"],
        ["Pointing left", "Thumbs down"],
    ]

    for sequence in test_sequences:
        print(
            f"Gestures: {sequence} -> Translation: "
            f"{translate_gesture_sequence(sequence)}"
        )