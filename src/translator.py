"""
Module 8: Gesture-to-Sentence Translator
--------------------------------------------
This module takes the sequence of recognized gestures (e.g.
["Hi, Hello!", "You"]) and tries to convert it into a natural,
grammatically correct English sentence (e.g. "Hello, how are you?").

How it works:
1. We keep a dictionary (GESTURE_TRANSLATIONS) that maps specific
   gesture sequences to hand-written natural sentences.
2. When translating, we check if the exact sequence the user signed
   matches a key in this dictionary.
3. If it matches, we return the natural sentence.
4. If NO exact match is found, we simply return the original gesture
   sequence joined together as-is (so nothing is ever lost/hidden -
   the user still sees what was recognized).

This is a simple, beginner-friendly "dictionary-based" translation
approach - not real NLP or grammar generation. It works well for a
small, fixed set of common gesture combinations.
"""

# The dictionary mapping gesture sequences to natural English sentences.
# The KEY must be a tuple (not a list) because tuples can be dictionary
# keys in Python, while lists cannot.
#
# Add more entries here as you train more gestures / think of useful
# combinations for your project.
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
    """
    Converts a list of recognized gestures into a natural English sentence.

    gesture_sequence: a list of gesture names in the order they were
                       signed, e.g. ["Hi, Hello!", "You"]

    Returns: a natural sentence (string) if an exact match is found in
             GESTURE_TRANSLATIONS, otherwise the original gesture
             sequence joined by spaces (so the user always sees SOMETHING
             meaningful, even for combinations we haven't mapped yet).
    """
    # Dictionaries can't use lists as keys, so we convert the list to a
    # tuple first (tuples are "list-like" but unchangeable, so Python
    # allows them as dictionary keys).
    sequence_key = tuple(gesture_sequence)

    # .get(key, default) looks up the key in the dictionary.
    # If it's not found, it returns the "default" value we provide,
    # instead of crashing with an error.
    fallback_text = " ".join(gesture_sequence)  # original sequence as plain text
    translated_sentence = GESTURE_TRANSLATIONS.get(sequence_key, fallback_text)

    return translated_sentence


# Quick manual test - only runs if this file is executed directly,
# not when imported into predict.py
if __name__ == "__main__":
    test_sequences = [
        ["Hi, Hello!", "You"],
        ["Thumbs up"],
        ["You", "Ok hand"],
        ["Pointing left", "Thumbs down"],  # no exact match -> should show as-is
    ]

    for sequence in test_sequences:
        print(f"Gestures: {sequence} -> Translation: {translate_gesture_sequence(sequence)}")