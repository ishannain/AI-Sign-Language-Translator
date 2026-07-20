"""
Module 1: Webcam Capture
-------------------------
This module opens the laptop/PC webcam using OpenCV, shows the live
video feed in a window, and displays the current FPS (Frames Per Second)
on screen. Press 'Q' to close the window and stop the program.

No AI / MediaPipe logic here yet — this is only the camera module.
"""

import cv2      # OpenCV library, used for camera access and image display
import time     # Used to calculate FPS (time between frames)


def open_camera(camera_index=0):
    """
    Tries to open the webcam and returns the camera object.
    camera_index=0 usually means the default/built-in webcam.
    """
    cap = cv2.VideoCapture(camera_index)  # Ask OpenCV to connect to the camera

    # If the camera did not open successfully, cap.isOpened() will be False
    if not cap.isOpened():
        raise IOError("Cannot open webcam. Please check if it is connected or being used by another app.")

    return cap  # Return the camera object so it can be used elsewhere


def calculate_fps(previous_time):
    """
    Calculates the current FPS based on the time taken to process
    one frame.
    previous_time: the timestamp recorded before this frame was processed.
    Returns: (fps, current_time) so the caller can update previous_time.
    """
    current_time = time.time()                     # Current timestamp
    time_difference = current_time - previous_time  # Time taken for one frame

    # Avoid division by zero in case time_difference is extremely small
    fps = 1 / time_difference if time_difference > 0 else 0

    return fps, current_time


def run_webcam_feed():
    """
    Main function that:
    1. Opens the webcam.
    2. Continuously reads frames.
    3. Displays the frame with FPS text on it.
    4. Exits when the user presses 'Q'.
    """
    try:
        cap = open_camera()  # Step 1: open the webcam safely
    except IOError as error:
        # Handle the case where the camera could not be opened
        print(f"Error: {error}")
        return  # Stop the program since there is no camera to read from

    previous_time = time.time()  # Starting time, used for the first FPS calculation

    print("Webcam started. Press 'Q' to quit.")

    while True:
        # ret: True/False -> tells us if the frame was read successfully
        # frame: the actual image captured from the webcam
        ret, frame = cap.read()

        # If the frame was not read correctly, stop the loop (handles camera errors)
        if not ret:
            print("Error: Failed to grab frame from webcam. Exiting.")
            break

        # Calculate FPS for this frame
        fps, previous_time = calculate_fps(previous_time)

        # Convert FPS to a clean string, e.g. "FPS: 29.8"
        fps_text = f"FPS: {fps:.1f}"

        # Draw the FPS text onto the frame
        # Parameters: image, text, position, font, font size, color(BGR), thickness
        cv2.putText(frame, fps_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Show the frame in a window titled "Webcam Feed"
        cv2.imshow("Webcam Feed", frame)

        # Wait 1 millisecond for a key press; check if it's 'q' or 'Q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Q pressed. Closing webcam.")
            break

    # Release the camera so other applications can use it
    cap.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()


# This ensures the code below only runs when this file is executed directly,
# not when it is imported as a module into another file.
if __name__ == "__main__":
    run_webcam_feed()