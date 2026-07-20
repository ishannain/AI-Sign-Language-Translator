"""
Module 3: Dataset Collection
------------------------------
This module lets us build our own hand-gesture image dataset.
It uses the webcam + MediaPipe hand detection (from Module 2) to find
a hand, draws a box around it, and lets us save cropped hand images
into folders named after the gesture (e.g. dataset/Hello/, dataset/Yes/).

Controls:
- Press 'S' -> save the current cropped hand image
- Press 'Q' -> quit the program

This module does NOT train any model. It only collects images.
"""

import cv2           # OpenCV: webcam access, image saving, drawing
import mediapipe as mp   # MediaPipe: hand detection
import os            # Used to create folders and check if they exist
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
    Calculates FPS based on time difference between frames.
    Returns (fps, current_time).
    """
    current_time = time.time()
    time_difference = current_time - previous_time
    fps = 1 / time_difference if time_difference > 0 else 0
    return fps, current_time


def get_hand_bounding_box(hand_landmarks, frame_width, frame_height, padding=20):
    """
    Calculates a rectangle (bounding box) that tightly surrounds the hand,
    based on the 21 landmark points.

    hand_landmarks: the 21 points detected by MediaPipe (values are 0-1,
                    normalized relative to image size)
    frame_width, frame_height: actual pixel size of the webcam frame
    padding: extra pixels added around the hand so we don't crop too tightly

    Returns: (x_min, y_min, x_max, y_max) in pixel coordinates
    """
    x_coords = []  # Will store all landmark x positions in pixels
    y_coords = []  # Will store all landmark y positions in pixels

    # Loop through all 21 landmark points
    for landmark in hand_landmarks.landmark:
        # landmark.x and landmark.y are normalized (0 to 1),
        # so we multiply by frame width/height to get actual pixel positions
        x_coords.append(int(landmark.x * frame_width))
        y_coords.append(int(landmark.y * frame_height))

    # Find the smallest and largest x/y values to form a rectangle
    x_min = max(min(x_coords) - padding, 0)              # don't go below 0
    y_min = max(min(y_coords) - padding, 0)              # don't go below 0
    x_max = min(max(x_coords) + padding, frame_width)    # don't exceed frame width
    y_max = min(max(y_coords) + padding, frame_height)   # don't exceed frame height

    return x_min, y_min, x_max, y_max


def setup_gesture_folder():
    """
    Asks the user for a gesture name, creates the main 'dataset' folder
    (if missing) and a subfolder for that specific gesture.
    Returns the path to the gesture folder.
    """
    # Create the main dataset folder if it doesn't already exist
    dataset_folder = "dataset"
    if not os.path.exists(dataset_folder):
        os.makedirs(dataset_folder)

    # Ask the user what gesture they are recording (e.g. "Hello", "Yes")
    gesture_name = input("Enter the gesture name (example: Hello, Thanks, Yes): ").strip()

    # Build the path for this gesture's folder, e.g. dataset/Hello
    gesture_folder = os.path.join(dataset_folder, gesture_name)

    # Create the gesture folder if it doesn't already exist
    if not os.path.exists(gesture_folder):
        os.makedirs(gesture_folder)

    return gesture_folder


def run_dataset_collector():
    """
    Main function that:
    1. Sets up the dataset folder for the chosen gesture.
    2. Opens the webcam and MediaPipe hand detector.
    3. Shows the live feed with a box drawn around the detected hand.
    4. Saves a cropped hand image to disk when 'S' is pressed.
    5. Displays how many images have been collected so far.
    6. Exits when 'Q' is pressed.
    """
    # Step 1: Ask for gesture name and prepare its folder
    gesture_folder = setup_gesture_folder()

    # Step 2: Open the webcam
    try:
        cap = open_camera()
    except IOError as error:
        print(f"Error: {error}")
        return

    # Set up MediaPipe hand detection (same settings as Module 2)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    # Count how many images already exist in this gesture's folder
    # (so if we run the program again, numbering continues instead of overwriting)
    image_count = len(os.listdir(gesture_folder))

    previous_time = time.time()
    print("Dataset collection started.")
    print("Press 'S' to save an image. Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to grab frame from webcam. Exiting.")
            break

        # Mirror the frame so it behaves like a normal selfie camera
        frame = cv2.flip(frame, 1)
        frame_height, frame_width, _ = frame.shape

        # Convert to RGB for MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        # This will hold the cropped hand image (if a hand is detected)
        cropped_hand = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw the landmark points and connections on the frame
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Get a bounding box (rectangle) around the hand
                x_min, y_min, x_max, y_max = get_hand_bounding_box(
                    hand_landmarks, frame_width, frame_height
                )

                # Draw the rectangle on the frame so we can see what will be saved
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

                # Crop the hand region out of the original frame
                cropped_hand = frame[y_min:y_max, x_min:x_max]

        # Calculate and show FPS
        fps, previous_time = calculate_fps(previous_time)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show how many images have been collected so far for this gesture
        cv2.putText(frame, f"Images collected: {image_count}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display the frame
        cv2.imshow("Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        # Save the cropped hand image when 'S' is pressed
        if key == ord('s'):
            if cropped_hand is not None and cropped_hand.size > 0:
                image_count += 1
                # Build a filename like dataset/Hello/Hello_1.jpg
                gesture_name = os.path.basename(gesture_folder)
                file_name = f"{gesture_name}_{image_count}.jpg"
                file_path = os.path.join(gesture_folder, file_name)

                cv2.imwrite(file_path, cropped_hand)  # Save the image to disk
                print(f"Saved: {file_path}")
            else:
                # No hand was detected, so there is nothing to save
                print("No hand detected. Image not saved.")

        # Quit when 'Q' is pressed
        if key == ord('q'):
            print("Q pressed. Closing.")
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run_dataset_collector()