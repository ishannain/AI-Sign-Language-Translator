import cv2
import mediapipe as mp
import joblib
import os
import time
from collections import deque, Counter
from translator import translate_gesture_sequence

SMOOTHING_WINDOW_SIZE = 5
CONFIDENCE_THRESHOLD = 80
HOLD_DURATION_SECONDS = 2


def open_camera(camera_index=0):
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise IOError("Cannot open webcam. Please check if it is connected or being used by another app.")

    return cap


def calculate_fps(previous_time):
    current_time = time.time()
    time_difference = current_time - previous_time
    fps = 1 / time_difference if time_difference > 0 else 0
    return fps, current_time


def load_model_and_encoder(
    model_path="trained_models/sign_language_model.pkl",
    encoder_path="trained_models/label_encoder.pkl"
):
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        raise FileNotFoundError(
            "Trained model or label encoder not found. Please run src/model/train_model.py first to train and save the model."
        )

    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)

    return model, label_encoder


def landmarks_to_features(hand_landmarks):
    features = []

    for landmark in hand_landmarks.landmark:
        features.append(landmark.x)
        features.append(landmark.y)
        features.append(landmark.z)

    return features


def get_smoothed_prediction(prediction_history):
    vote_counts = Counter(prediction_history)
    most_common_label, _ = vote_counts.most_common(1)[0]
    return most_common_label


def run_prediction():
    try:
        model, label_encoder = load_model_and_encoder()
    except FileNotFoundError as error:
        print(f"Error: {error}")
        return

    try:
        cap = open_camera()
    except IOError as error:
        print(f"Error: {error}")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    prediction_history = deque(maxlen=SMOOTHING_WINDOW_SIZE)

    sentence = []
    last_stable_label = None
    hold_start_time = None
    already_added = False

    previous_time = time.time()

    print("Real-time prediction started. Press 'C' to clear sentence, 'Q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to grab frame from webcam. Exiting.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        display_label = "No Gesture Detected"
        confidence_text = ""

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                features = landmarks_to_features(hand_landmarks)

                prediction_encoded = model.predict([features])[0]
                current_label = label_encoder.inverse_transform(
                    [prediction_encoded]
                )[0]

                confidence = 0

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([features])[0]
                    confidence = max(probabilities) * 100
                    confidence_text = f"Confidence: {confidence:.1f}%"

                if confidence >= CONFIDENCE_THRESHOLD:
                    prediction_history.append(current_label)

        else:
            prediction_history.clear()
            last_stable_label = None
            hold_start_time = None
            already_added = False

        if len(prediction_history) > 0:
            display_label = get_smoothed_prediction(prediction_history)

        if display_label != "No Gesture Detected":
            if display_label != last_stable_label:
                last_stable_label = display_label
                hold_start_time = time.time()
                already_added = False
            else:
                held_duration = time.time() - hold_start_time

                if (
                    held_duration >= HOLD_DURATION_SECONDS
                    and not already_added
                ):
                    sentence.append(display_label)
                    already_added = True
        else:
            last_stable_label = None
            hold_start_time = None
            already_added = False

        fps, previous_time = calculate_fps(previous_time)

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Gesture: {display_label}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        if confidence_text:
            cv2.putText(
                frame,
                confidence_text,
                (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

        sentence_text = "Sentence: " + " ".join(sentence)

        cv2.putText(
            frame,
            sentence_text,
            (10, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        translation_text = (
            "Translation: " +
            translate_gesture_sequence(sentence)
        )

        cv2.putText(
            frame,
            translation_text,
            (10, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 200, 255),
            2
        )

        cv2.imshow("Sign Language Prediction", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            sentence = []
            print("Sentence cleared.")

        if key == ord('q'):
            print("Q pressed. Closing.")
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run_prediction()