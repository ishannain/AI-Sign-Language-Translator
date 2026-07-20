# """
# Module 9 (Simple Version): Minimal GUI
# ------------------------------------------
# A very simple desktop window for the sign language translator.
# No fancy cards or extra styling - just:
# - The live webcam feed
# - The currently detected gesture, shown as big text
# - The sentence built so far
# - Two buttons: Clear and Quit

# Reuses all the ML logic from predict.py and translator.py - this file
# only builds the simple window on top of it.

# Run this file to start the app:
#     python src/simple_gui.py
# """

# import cv2                      # OpenCV: webcam access and image processing
# import mediapipe as mp          # MediaPipe: hand landmark detection
# import time                     # Used for FPS and hold-timers
# import tkinter as tk            # Tkinter: Python's built-in GUI toolkit
# from collections import deque   # Rolling window of recent predictions (for smoothing)
# from PIL import Image, ImageTk  # Converts OpenCV frames into something Tkinter can display

# # Reuse everything already built - no duplicated ML logic here.
# from predict import (
#     open_camera,
#     load_model_and_encoder,
#     landmarks_to_features,
#     get_smoothed_prediction,
#     SMOOTHING_WINDOW_SIZE,
#     CONFIDENCE_THRESHOLD,
#     HOLD_DURATION_SECONDS,
# )
# from translator import translate_gesture_sequence


# class SimpleApp:
#     """
#     Keeps track of everything the app needs (camera, model, current
#     sentence, timers) so our button clicks and the repeating update
#     loop can all access the same shared state.
#     """

#     def __init__(self, root):
#         self.root = root
#         self.root.title("Sign Language Translator")
#         self.root.configure(bg="white")

#         # Load the trained model + label encoder (from Module 5)
#         self.model, self.label_encoder = load_model_and_encoder()

#         # Open the webcam
#         self.cap = open_camera()

#         # Force a smaller, fixed capture size. Without this, some webcams
#         # (especially on Mac) default to a very large resolution (e.g.
#         # 1280x720+), which makes the window taller than the screen -
#         # pushing the buttons below the visible area.
#         self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#         self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

#         # Set up MediaPipe hand detection
#         mp_hands = mp.solutions.hands
#         self.mp_drawing = mp.solutions.drawing_utils
#         self.mp_hands = mp_hands
#         self.hands = mp_hands.Hands(mayrr dekho maine x_num_hands=1,
#                                       min_detection_confidence=0.7,
#                                       min_tracking_confidence=0.7)

#         # State for smoothing + sentence formation (same logic as predict.py)
#         self.prediction_history = deque(maxlen=SMOOTHING_WINDOW_SIZE)
#         self.sentence = []
#         self.last_stable_label = None
#         self.hold_start_time = None
#         self.already_added = False

#         # Keep a reference to the current image, otherwise it gets
#         # garbage-collected and the video goes blank.
#         self.current_photo = None

#         # ---- Simple widgets, stacked top to bottom ----
#         self.video_label = tk.Label(root)
#         self.video_label.pack(padx=10, pady=10)

#         self.gesture_text = tk.Label(root, text="No Gesture Detected",
#                                        font=("Helvetica", 22, "bold"))
#         self.gesture_text.pack(pady=(0, 5))

#         self.sentence_text = tk.Label(root, text="Sentence: ",
#                                         font=("Helvetica", 14), wraplength=500)
#         self.sentence_text.pack(pady=(0, 15))

#         button_row = tk.Frame(root)
#         button_row.pack(pady=(0, 15))

#         tk.Button(button_row, text="Clear", command=self.clear_sentence,
#                    font=("Helvetica", 12), width=10).pack(side="left", padx=10)
#         tk.Button(button_row, text="Quit", command=self.on_close,
#                    font=("Helvetica", 12), width=10).pack(side="left", padx=10)

#         self.root.protocol("WM_DELETE_WINDOW", self.on_close)

#         # Start the repeating update loop (this replaces the old "while True")
#         self.update_frame()

#     def clear_sentence(self):
#         """Runs when the Clear button is clicked."""
#         self.sentence = []

#     def update_frame(self):
#         """Runs once per frame: reads the camera, predicts, updates the window."""
#         ret, frame = self.cap.read()
#         if not ret:
#             self.root.after(15, self.update_frame)
#             return

#         frame = cv2.flip(frame, 1)  # mirror the feed

#         # Use a SEPARATE copy for MediaPipe's detection input, since we
#         # still need the original 'frame' (in BGR) to draw landmarks onto.
#         detection_input = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = self.hands.process(detection_input)

#         display_label = "No Gesture Detected"

#         if results.multi_hand_landmarks:
#             for hand_landmarks in results.multi_hand_landmarks:
#                 self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

#                 features = landmarks_to_features(hand_landmarks)
#                 prediction_encoded = self.model.predict([features])[0]
#                 current_label = self.label_encoder.inverse_transform([prediction_encoded])[0]

#                 confidence = 0
#                 if hasattr(self.model, "predict_proba"):
#                     probabilities = self.model.predict_proba([features])[0]
#                     confidence = max(probabilities) * 100

#                 if confidence >= CONFIDENCE_THRESHOLD:
#                     self.prediction_history.append(current_label)
#         else:
#             self.prediction_history.clear()
#             self.last_stable_label = None
#             self.hold_start_time = None
#             self.already_added = False

#         if len(self.prediction_history) > 0:
#             display_label = get_smoothed_prediction(self.prediction_history)

#         # Sentence formation: same hold-timer logic as predict.py
#         if display_label != "No Gesture Detected":
#             if display_label != self.last_stable_label:
#                 self.last_stable_label = display_label
#                 self.hold_start_time = time.time()
#                 self.already_added = False
#             else:
#                 held_duration = time.time() - self.hold_start_time
#                 if held_duration >= HOLD_DURATION_SECONDS and not self.already_added:
#                     self.sentence.append(display_label)
#                     self.already_added = True
#         else:
#             self.last_stable_label = None
#             self.hold_start_time = None
#             self.already_added = False

#         # ---- Update the simple text widgets ----
#         self.gesture_text.config(text=display_label)

#         sentence_display = " ".join(self.sentence) if self.sentence else "(hold a gesture to begin)"
#         translation = translate_gesture_sequence(self.sentence) if self.sentence else ""
#         self.sentence_text.config(text=f"Sentence: {sentence_display}\nTranslation: {translation}")

#         # ---- Show the video frame in the window ----
#         # Convert to RGB for display now, AFTER landmarks were drawn onto
#         # 'frame' above - this is what makes the landmarks actually visible.
#         display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         image = Image.fromarray(display_frame)
#         self.current_photo = ImageTk.PhotoImage(image)
#         self.video_label.config(image=self.current_photo)

#         self.root.after(15, self.update_frame)

#     def on_close(self):
#         """Cleans up the camera and closes the window."""
#         self.cap.release()
#         self.hands.close()
#         self.root.destroy()


# if __name__ == "__main__":
#     root = tk.Tk()
#     app = SimpleApp(root)
#     root.mainloop()