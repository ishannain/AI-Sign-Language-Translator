import cv2
import mediapipe as mp
import os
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


def get_hand_bounding_box(hand_landmarks, frame_width, frame_height, padding=20):
    x_coords = []
    y_coords = []

    for landmark in hand_landmarks.landmark:
        x_coords.append(int(landmark.x * frame_width))
        y_coords.append(int(landmark.y * frame_height))

    x_min = max(min(x_coords) - padding, 0)
    y_min = max(min(y_coords) - padding, 0)
    x_max = min(max(x_coords) + padding, frame_width)
    y_max = min(max(y_coords) + padding, frame_height)

    return x_min, y_min, x_max, y_max


def setup_gesture_folder():
    dataset_folder = "dataset"

    if not os.path.exists(dataset_folder):
        os.makedirs(dataset_folder)

    gesture_name = input("Enter the gesture name (example: Hello, Thanks, Yes): ").strip()

    gesture_folder = os.path.join(dataset_folder, gesture_name)

    if not os.path.exists(gesture_folder):
        os.makedirs(gesture_folder)

    return gesture_folder


def run_dataset_collector():
    gesture_folder = setup_gesture_folder()

    try:
        cap = open_camera()
    except IOError as error:
        print(f"Error: {error}")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    image_count = len(os.listdir(gesture_folder))

    previous_time = time.time()

    print("Dataset collection started.")
    print("Press 'S' to save an image. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to grab frame from webcam. Exiting.")
            break

        frame = cv2.flip(frame, 1)
        frame_height, frame_width, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        cropped_hand = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                x_min, y_min, x_max, y_max = get_hand_bounding_box(
                    hand_landmarks,
                    frame_width,
                    frame_height
                )

                cv2.rectangle(
                    frame,
                    (x_min, y_min),
                    (x_max, y_max),
                    (255, 0, 0),
                    2
                )

                cropped_hand = frame[y_min:y_max, x_min:x_max]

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
            f"Images collected: {image_count}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if cropped_hand is not None and cropped_hand.size > 0:
                image_count += 1

                gesture_name = os.path.basename(gesture_folder)
                file_name = f"{gesture_name}_{image_count}.jpg"
                file_path = os.path.join(gesture_folder, file_name)

                cv2.imwrite(file_path, cropped_hand)
                print(f"Saved: {file_path}")
            else:
                print("No hand detected. Image not saved.")

        if key == ord('q'):
            print("Q pressed. Closing.")
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run_dataset_collector()