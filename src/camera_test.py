import cv2  # OpenCV library for camera access

# Try camera indexes 0, 1, 2 until one works
cap = None
working_index = None

for index in range(3):
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        working_index = index
        break  # Stop as soon as we find a working camera
    cap.release()  # Release before trying the next index

# If no camera was found, print error and stop the program
if working_index is None:
    print("Error: No camera found on index 0, 1, or 2. Please check your webcam connection.")
    exit()

print(f"Camera found at index {working_index}. Starting feed...")

while True:
    ret, frame = cap.read()  # Read one frame from the camera

    if not ret:
        print("Error: Failed to read frame from camera. Exiting.")
        break

    cv2.imshow("Camera Test", frame)  # Show the frame in a window

    # Exit loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Q pressed. Exiting.")
        break

cap.release()          # Free the camera
cv2.destroyAllWindows()  # Close the window