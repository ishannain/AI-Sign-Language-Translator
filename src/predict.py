"""
Module 6: Real-Time Gesture Prediction
------------------------------------------
This module uses everything we built so far:
- The webcam (Module 1)
- MediaPipe hand landmark detection (Module 2)
- The trained RandomForest model + label encoder (Module 5)

It detects a hand live from the webcam, extracts the same 21 landmarks
(63 numbers) used during training, feeds them into the trained model,
and displays the predicted gesture + confidence on screen in real time.

Two improvements added in this version:
1. Confidence threshold - a prediction is only trusted if the model is
   at least CONFIDENCE_THRESHOLD% sure. Otherwise it's ignored.
2. Smoothing (majority voting) - instead of trusting every single frame
   (which can flicker due to small hand movements or lighting), we look
   at the last SMOOTHING_WINDOW_SIZE frames and show whichever gesture
   was predicted most often among them. This makes the on-screen result
   much more stable.

Sentence formation:
If the same gesture is held steadily for more than HOLD_DURATION_SECONDS
(2 seconds), it gets added as a "word" to an on-screen sentence. This lets
you form simple sentences by holding one gesture at a time.

Translation (Module 8, in translator.py):
The recognized gesture sequence is also passed through a dictionary-based
translator, which converts known sequences into natural English sentences
(e.g. ["Hi, Hello!", "You"] -> "Hello, how are you?"). If the exact
sequence isn't in the dictionary, the original gesture sequence is shown
instead - nothing is ever hidden from the user.

Controls:
- Press 'C' to clear the sentence
- Press 'Q' to quit
"""

import cv2           # OpenCV: webcam access and display
import mediapipe as mp   # MediaPipe: hand landmark detection
import joblib        # Used to load the saved model and label encoder
import os            # Used to check that model files exist
import time          # Used to calculate FPS
from collections import deque, Counter  # deque: fixed-size rolling history of recent predictions
                                          # Counter: used to find the most common prediction (majority vote)
from translator import translate_gesture_sequence  # Module 8: converts gesture sequence -> natural sentence

# How many of the most recent frames we look at when smoothing predictions.
# A bigger number = smoother but slower to react to a NEW gesture.
# A smaller number = faster to react, but a little more prone to flicker.
# 5 is a good balance for real-time use (at ~15-30 FPS, that's under half a second).
SMOOTHING_WINDOW_SIZE = 5

# Minimum confidence (as a percentage) required before we trust a prediction at all.
# Anything below this is treated as "No Gesture Detected".
CONFIDENCE_THRESHOLD = 80

# How many seconds a gesture must be held steadily before it gets added
# to the sentence. This stops the same gesture from being added over
# and over every single frame while you're just holding your hand still.
HOLD_DURATION_SECONDS = 2


def open_camera(camera_index=0):
    """
    Opens the webcam and returns the camera object.
    Raises an error if the camera cannot be opened.
    """
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise IOError("Cannot open webcam. Please check if it is connected or being used by another app.")

    return cap


def calculate_fps(previous_time):
    """
    Calculates FPS based on the time difference between frames.
    Returns (fps, current_time).
    """
    current_time = time.time()
    time_difference = current_time - previous_time
    fps = 1 / time_difference if time_difference > 0 else 0
    return fps, current_time


def load_model_and_encoder(model_path="trained_models/sign_language_model.pkl",
                            encoder_path="trained_models/label_encoder.pkl"):
    """
    Loads the trained RandomForest model and the label encoder from disk.
    Raises a clear error if either file is missing, so we fail early
    instead of crashing later with a confusing message.
    """
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        raise FileNotFoundError(
            "Trained model or label encoder not found. "
            "Please run src/model/train_model.py first to train and save the model."
        )

    model = joblib.load(model_path)          # Load the trained RandomForestClassifier
    label_encoder = joblib.load(encoder_path)  # Load the label encoder (number <-> gesture name)
    return model, label_encoder


def landmarks_to_features(hand_landmarks):
    """
    Converts MediaPipe's hand_landmarks object into a flat list of 63 numbers:
    [x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]

    This must match EXACTLY the same order used when we built the
    training CSV in Module 4, otherwise the model's predictions
    will be meaningless.
    """
    features = []
    for landmark in hand_landmarks.landmark:  # loop through all 21 points
        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)
    return features


def get_smoothed_prediction(prediction_history):
    """
    Looks at the last few predictions (stored in prediction_history) and
    returns whichever gesture appeared the MOST times — this is called
    "majority voting".

    Why we need this: MediaPipe + the model predict a gesture on EVERY
    single frame. Even when your hand is steady, tiny hand shake or
    lighting changes can cause one random wrong frame here and there.
    By looking at the last 10 frames and picking the most common answer,
    a single odd frame gets "outvoted" by the correct, consistent ones.

    prediction_history: a deque containing the last N predicted labels
    Returns: the most common label in that history.
    """
    # Counter counts how many times each label appears, e.g. {"Hello": 8, "Yes": 2}
    vote_counts = Counter(prediction_history)

    # most_common(1) returns a list like [("Hello", 8)]; we grab the label itself
    most_common_label, _ = vote_counts.most_common(1)[0]
    return most_common_label


def run_prediction():
    """
    Main function that:
    1. Loads the trained model and label encoder.
    2. Opens the webcam and MediaPipe hand detector.
    3. For each frame, detects the hand and extracts landmarks.
    4. Feeds the landmarks into the model to predict the gesture.
    5. Displays the predicted gesture and confidence on screen.
    6. Exits when 'Q' is pressed.
    """
    # Step 1: Load the trained model and label encoder
    try:
        model, label_encoder = load_model_and_encoder()
    except FileNotFoundError as error:
        print(f"Error: {error}")
        return

    # Step 2: Open the webcam
    try:
        cap = open_camera()
    except IOError as error:
        print(f"Error: {error}")
        return

    # Set up MediaPipe hand detection (same settings as previous modules)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    # This deque stores the last SMOOTHING_WINDOW_SIZE predictions.
    # maxlen=SMOOTHING_WINDOW_SIZE means once it's full, adding a new item
    # automatically drops the oldest one - so it always holds only the
    # most recent frames' predictions.
    prediction_history = deque(maxlen=SMOOTHING_WINDOW_SIZE)

    # --- Variables for sentence formation ---
    sentence = []              # list of words/gestures added so far, e.g. ["Hello", "You"]
    last_stable_label = None   # the gesture we were holding steady the previous frame
    hold_start_time = None     # when we started holding the CURRENT gesture steady
    already_added = False      # True once the current held gesture has been added to the sentence,
                                # so we don't keep appending it again every frame while still holding it

    previous_time = time.time()
    print("Real-time prediction started. Press 'C' to clear sentence, 'Q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to grab frame from webcam. Exiting.")
            break

        # Mirror the frame so it behaves like a normal selfie camera
        frame = cv2.flip(frame, 1)

        # Convert to RGB for MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # display_label is what we actually show on screen this frame.
        # We default to "No Gesture Detected" and only override it below
        # if we get a hand AND that hand's prediction passes our checks.
        display_label = "No Gesture Detected"
        confidence_text = ""

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmark points and connections on the frame
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Convert the landmarks into the same 63-number format used in training
                features = landmarks_to_features(hand_landmarks)

                # The model expects a 2D list: one row per sample.
                # We only have one hand, so we wrap our features in an extra list: [features]
                prediction_encoded = model.predict([features])[0]

                # Convert the predicted number back into the gesture name (e.g. "Hello")
                current_label = label_encoder.inverse_transform([prediction_encoded])[0]

                # Get the confidence (probability) for this prediction.
                # RandomForestClassifier supports predict_proba, which gives a probability
                # for every possible gesture; we take the highest one.
                confidence = 0
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([features])[0]
                    confidence = max(probabilities) * 100  # highest probability, as a percentage
                    confidence_text = f"Confidence: {confidence:.1f}%"

                # Only trust this frame's prediction if the model is confident enough.
                # Low-confidence frames are just ignored - we don't add them to history,
                # so a single uncertain frame can't drag down an otherwise steady gesture.
                if confidence >= CONFIDENCE_THRESHOLD:
                    prediction_history.append(current_label)
        else:
            # No hand visible this frame at all - clear the history immediately.
            # Without this, the last predicted gesture would keep showing on
            # screen (since it's still "the majority" of an old, stale history)
            # even after you've pulled your hand away.
            prediction_history.clear()
            # Also reset the hold timer, since there's no gesture being held anymore.
            last_stable_label = None
            hold_start_time = None
            already_added = False

        # Only show a smoothed prediction once we actually have some history
        # to vote on. If prediction_history is empty (e.g. no hand yet, or
        # every recent frame was low-confidence), we keep "No Gesture Detected".
        if len(prediction_history) > 0:
            display_label = get_smoothed_prediction(prediction_history)

        # --- Sentence formation logic ---
        # We only care about "real" gestures here, not the "No Gesture Detected" placeholder.
        if display_label != "No Gesture Detected":
            if display_label != last_stable_label:
                # The gesture just changed (or we just started holding one) -
                # start a fresh timer for THIS gesture.
                last_stable_label = display_label
                hold_start_time = time.time()
                already_added = False  # this new gesture hasn't been added yet
            else:
                # Same gesture as last frame - check how long we've been holding it.
                held_duration = time.time() - hold_start_time

                # Once we've held it long enough, AND we haven't already added
                # this particular hold to the sentence, add it now.
                if held_duration >= HOLD_DURATION_SECONDS and not already_added:
                    sentence.append(display_label)
                    already_added = True  # prevents adding the same hold again every frame
        else:
            # No real gesture right now - nothing is being held, so reset the timer.
            last_stable_label = None
            hold_start_time = None
            already_added = False

        # Calculate and show FPS
        fps, previous_time = calculate_fps(previous_time)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show the smoothed, confidence-checked gesture prediction
        cv2.putText(frame, f"Gesture: {display_label}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Show this frame's raw confidence, if we have one
        if confidence_text:
            cv2.putText(frame, confidence_text, (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Show the raw sentence built so far by joining all added gestures with spaces
        sentence_text = "Sentence: " + " ".join(sentence)
        cv2.putText(frame, sentence_text, (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Translate the gesture sequence into a natural English sentence (Module 8).
        # If no exact mapping exists, translate_gesture_sequence() just returns
        # the same gesture sequence as plain text, so this is always safe to show.
        translation_text = "Translation: " + translate_gesture_sequence(sentence)
        cv2.putText(frame, translation_text, (10, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        cv2.imshow("Sign Language Prediction", frame)

        key = cv2.waitKey(1) & 0xFF

        # Clear the sentence when 'C' is pressed
        if key == ord('c'):
            sentence = []
            print("Sentence cleared.")

        # Quit when 'Q' is pressed
        if key == ord('q'):
            print("Q pressed. Closing.")
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run_prediction()