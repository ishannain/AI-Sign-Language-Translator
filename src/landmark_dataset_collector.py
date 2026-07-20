import cv2
import mediapipe as mp
import os
import csv
import time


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


def build_csv_header():
    header = []

    for i in range(21):
        header.append(f"x{i}")
        header.append(f"y{i}")
        header.append(f"z{i}")

    header.append("label")
    return header


def setup_csv_file():
    dataset_folder = "dataset"

    if not os.path.exists(dataset_folder):
        os.makedirs(dataset_folder)

    csv_path = os.path.join(dataset_folder, "hand_landmarks.csv")

    if not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(build_csv_header())

    return csv_path


def count_existing_samples(csv_path):
    with open(csv_path, mode="r") as file:
        row_count = sum(1 for _ in file)

    return max(row_count - 1, 0)


def landmarks_to_row(hand_landmarks, label):
    row = []

    for landmark in hand_landmarks.landmark:
        row.append(landmark.x)
        row.append(landmark.y)
        row.append(landmark.z)

    row.append(label)
    return row


def run_landmark_collector():
    csv_path = setup_csv_file()

    label = input("Enter the gesture label (example: Hello, Thanks, Yes): ").strip()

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

    sample_count = count_existing_samples(csv_path)

    previous_time = time.time()

    print("Landmark collection started.")
    print("Press 'S' to save a sample. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to grab frame from webcam. Exiting.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_hand_landmarks = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )
                current_hand_landmarks = hand_landmarks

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
            f"Samples collected: {sample_count}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Label: {label}",
            (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Landmark Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if current_hand_landmarks is not None:
                row = landmarks_to_row(current_hand_landmarks, label)

                with open(csv_path, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(row)

                sample_count += 1
                print(f"Saved sample #{sample_count} for label '{label}'")
            else:
                print("No hand detected. Sample not saved.")

        if key == ord('q'):
            print("Q pressed. Closing.")
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run_landmark_collector()