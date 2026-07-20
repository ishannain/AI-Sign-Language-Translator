"""
Module 4: Landmark Dataset Collector
--------------------------------------
Instead of saving cropped hand IMAGES (like dataset_collector.py does),
this module saves the hand's 21 landmark points (x, y, z for each = 63
numbers) into a CSV file, along with a label telling us which gesture
those numbers belong to.

Why landmarks instead of images?
Landmarks are just 63 numbers per sample, so the dataset is tiny and
the model we train later (Module 5) can learn from far less data and
train almost instantly, compared to training on raw images.

Controls:
- Press 'S' -> save the current hand's landmarks as one row in the CSV
- Press 'Q' -> quit the program

This module does NOT train any model. It only collects landmark data.
"""

import cv2           # OpenCV: webcam access and display
import mediapipe as mp   # MediaPipe: hand landmark detection
import os            # Used to create the dataset folder and check files
import csv           # Used to read/write the CSV file
import time          # Used to calculate FPS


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


def build_csv_header():
    """
    Builds the column names for our CSV file.
    We have 21 landmarks, each with x, y, z values, so:
    x0, y0, z0, x1, y1, z1, ..., x20, y20, z20, label
    """
    header = []
    for i in range(21):  # landmark indexes 0 to 20
        header.append(f"x{i}")
        header.append(f"y{i}")
        header.append(f"z{i}")
    header.append("label")  # last column is the gesture name
    return header


def setup_csv_file():
    """
    Makes sure the 'dataset' folder and the CSV file exist.
    If the CSV file doesn't exist yet, creates it and writes the header row.
    Returns the full path to the CSV file.
    """
    dataset_folder = "dataset"
    if not os.path.exists(dataset_folder):
        os.makedirs(dataset_folder)

    csv_path = os.path.join(dataset_folder, "hand_landmarks.csv")

    # Only write the header if the file doesn't already exist,
    # otherwise we would overwrite previously collected data every time.
    if not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(build_csv_header())

    return csv_path


def count_existing_samples(csv_path):
    """
    Counts how many data rows already exist in the CSV
    (so the on-screen counter continues correctly across runs).
    Subtracts 1 to exclude the header row.
    """
    with open(csv_path, mode="r") as file:
        row_count = sum(1 for _ in file)
    return max(row_count - 1, 0)  # -1 for header, never go below 0


def landmarks_to_row(hand_landmarks, label):
    """
    Converts MediaPipe's hand_landmarks object into one CSV row:
    [x0, y0, z0, x1, y1, z1, ..., x20, y20, z20, label]
    """
    row = []
    for landmark in hand_landmarks.landmark:  # loop through all 21 points
        row.append(landmark.x)
        row.append(landmark.y)
        row.append(landmark.z)
    row.append(label)  # add the gesture label at the end
    return row


def run_landmark_collector():
    """
    Main function that:
    1. Sets up the CSV file (creates it with headers if needed).
    2. Asks the user for the gesture label.
    3. Opens the webcam and MediaPipe hand detector.
    4. Shows the live feed with landmarks drawn on the hand.
    5. Saves one row of landmark data to the CSV when 'S' is pressed.
    6. Displays how many samples have been collected so far.
    7. Exits when 'Q' is pressed.
    """
    # Step 1: Make sure the CSV file exists with proper headers
    csv_path = setup_csv_file()

    # Step 2: Ask the user what gesture they are recording
    label = input("Enter the gesture label (example: Hello, Thanks, Yes): ").strip()

    # Step 3: Open the webcam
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

    # Count how many samples already exist so numbering continues correctly
    sample_count = count_existing_samples(csv_path)

    previous_time = time.time()
    print("Landmark collection started.")
    print("Press 'S' to save a sample. Press 'Q' to quit.")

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

        # This will hold the detected hand's landmarks (if any)
        current_hand_landmarks = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw landmark points and connections on the frame
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                current_hand_landmarks = hand_landmarks  # remember it for saving

        # Calculate and show FPS
        fps, previous_time = calculate_fps(previous_time)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show how many samples have been collected so far
        cv2.putText(frame, f"Samples collected: {sample_count}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show which gesture label is currently being recorded
        cv2.putText(frame, f"Label: {label}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Landmark Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        # Save the current landmarks as one CSV row when 'S' is pressed
        if key == ord('s'):
            if current_hand_landmarks is not None:
                row = landmarks_to_row(current_hand_landmarks, label)

                # Open the CSV in "append" mode so we add a row without
                # erasing what was already saved
                with open(csv_path, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(row)

                sample_count += 1
                print(f"Saved sample #{sample_count} for label '{label}'")
            else:
                print("No hand detected. Sample not saved.")

        # Quit when 'Q' is pressed
        if key == ord('q'):
            print("Q pressed. Closing.")
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run_landmark_collector()