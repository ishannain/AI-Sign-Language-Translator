"""
Module 2: Hand Detection
--------------------------
This module uses MediaPipe Hands to detect a single hand from the webcam
feed, draws all 21 hand landmarks (key points) and the connections (lines)
between them, and shows the current FPS on screen.

This is purely detection + visualization.
No dataset creation, no machine learning model here yet.
"""

import cv2          # OpenCV: used for webcam access and drawing/display
import mediapipe as mp  # MediaPipe: used for hand landmark detection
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
    Calculates FPS based on the time difference between the current
    frame and the previous frame. Returns (fps, current_time).
    """
    current_time = time.time()
    time_difference = current_time - previous_time
    fps = 1 / time_difference if time_difference > 0 else 0
    return fps, current_time


def run_hand_detection():
    """
    Main function that:
    1. Opens the webcam.
    2. Sets up MediaPipe Hands for detecting one hand.
    3. Reads each frame, mirrors it, and detects hand landmarks.
    4. Draws the landmarks and connections on the frame.
    5. Displays FPS.
    6. Exits when 'q' is pressed.
    """
    try:
        cap = open_camera()
    except IOError as error:
        print(f"Error: {error}")
        return

    # mp.solutions.hands is MediaPipe's ready-made hand tracking module
    mp_hands = mp.solutions.hands

    # mp_drawing has helper functions to draw landmarks and connections easily
    mp_drawing = mp.solutions.drawing_utils

    # Create a Hands object with our settings:
    # max_num_hands=1        -> we only want to detect ONE hand
    # min_detection_confidence -> how sure MediaPipe must be to say "this is a hand" (0 to 1)
    # min_tracking_confidence  -> how sure it must be to keep tracking the hand across frames
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    previous_time = time.time()
    print("Hand detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Error: Failed to grab frame from webcam. Exiting.")
            break

        # Mirror the frame horizontally (flip code 1 = flip around y-axis)
        # This makes the feed behave like a normal mirror/selfie camera,
        # so moving your hand right on screen matches moving it right in real life.
        frame = cv2.flip(frame, 1)

        # MediaPipe expects images in RGB format, but OpenCV captures in BGR.
        # So we convert the color format before processing.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run hand detection on the current frame
        results = hands.process(rgb_frame)

        # If MediaPipe found at least one hand in the frame...
        if results.multi_hand_landmarks:
            # Loop through detected hands (here, at most 1, since max_num_hands=1)
            for hand_landmarks in results.multi_hand_landmarks:
                # Draw the 21 landmark points AND the connecting lines
                # between them directly onto the frame (in BGR, since that's
                # what OpenCV will display).
                mp_drawing.draw_landmarks(
                    frame,                          # image to draw on
                    hand_landmarks,                 # the 21 landmark points
                    mp_hands.HAND_CONNECTIONS        # which points to connect with lines
                )

        # Calculate and display FPS
        fps, previous_time = calculate_fps(previous_time)
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show the final frame
        cv2.imshow("Hand Detection", frame)

        # Exit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Q pressed. Closing.")
            break

    # Clean up: release camera and close MediaPipe hands object
    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    run_hand_detection()