import os
import json
import tkinter as tk
from tkinter import messagebox
import cv2
import re
import shutil
import speech_recognition as sr
import numpy as np
import tensorflow as tf
import mediapipe as mp
import pyttsx3 
from PIL import Image, ImageTk  # Import Pillow
import threading
from gtts import gTTS
import pygame
import time

# Load the mapping for text to sign language videos
json_file_path = r'F:\sign\mapping.json'
with open(json_file_path, 'r') as f:
    video_mapping = json.load(f)

# Load Alphanumeric Model
model = tf.keras.models.load_model("sign_language_model.h5")

# Define Gesture Labels Dictionary
gesture_labels = {
    0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9",
    10: "A", 11: "B", 12: "C", 13: "D", 14: "E", 15: "F", 16: "G", 17: "H", 18: "I", 19: "J",
    20: "K", 21: "L", 22: "M", 23: "N", 24: "O", 25: "P", 26: "Q", 27: "R", 28: "S", 29: "T",
    30: "U", 31: "V", 32: "W", 33: "X", 34: "Y", 35: "Z"
}

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Define Column Names for sign recognition
columns = []
for hand in ["Right", "Left"]:
    for i in range(21):
        columns.extend([f"{hand}_Lmk{i}_x", f"{hand}_Lmk{i}_y", f"{hand}_Lmk{i}_z"])
columns.extend(["Left_Hand_Present", "Right_Hand_Present"])

# Output directory for text-to-sign and audio-to-sign video playback
output_directory = r'F:\sign\OUTPUT'
if not os.path.exists(output_directory):
    os.makedirs(output_directory)

# Function for cleaning text
def clean_text(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text).lower()

# Play video function
def play_video(video_paths):
    if not video_paths:
        messagebox.showerror("Error", "No sign language videos found for the input text.")
        return

    for video_path in video_paths:
        if os.path.exists(video_path):
            video_filename = os.path.basename(video_path)
            output_video_path = os.path.join(output_directory, video_filename)
            shutil.copy2(video_path, output_video_path)

            cap = cv2.VideoCapture(video_path)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                resized_frame = cv2.resize(frame, (640, 480))
                cv2.imshow("Sign Language Video", resized_frame)
                if cv2.waitKey(25) & 0xFF == ord("q"):
                    break
            cap.release()
    cv2.destroyAllWindows()

# Sign-to-text function
def sign_to_text():
    cap = cv2.VideoCapture(0)
    sign_text = ""

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        landmark_data = np.zeros(len(columns))
        left_present, right_present = 0, 0

        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                handedness = results.multi_handedness[hand_idx].classification[0].label

                if handedness == "Left":
                    left_present = 1
                    hand_prefix = "Right"
                else:
                    right_present = 1
                    hand_prefix = "Left"

                for i, landmark in enumerate(hand_landmarks.landmark):
                    x, y, z = landmark.x, landmark.y, landmark.z
                    idx = columns.index(f"{hand_prefix}_Lmk{i}_x")
                    landmark_data[idx:idx+3] = [x, y, z]

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        landmark_data[-2] = right_present
        landmark_data[-1] = left_present

        input_data = np.array(landmark_data, dtype=np.float32).reshape(1, 128, 1)
        prediction = model.predict(input_data)
        predicted_class = np.argmax(prediction)

        predicted_label = gesture_labels.get(predicted_class, "Unknown")
        sign_text += predicted_label

        cv2.putText(frame, f"Gesture: {predicted_label}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Sign Language Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if sign_text:
        messagebox.showinfo("Sign to Text", f"Recognized Text: {sign_text}")
    else:
        messagebox.showinfo("Sign to Text", "No signs were detected.")

def sign_to_audio():
    cap = cv2.VideoCapture(0)
    os.makedirs("audio_output", exist_ok=True)  # Create folder for audio files
    pygame.mixer.init()
    
    last_spoken_sign = None
    frame_count = 0  # Initialize frame count
    prediction_threshold = 0.5  # Set a threshold for gesture recognition confidence
    audio_delay = 2  # Set a delay of 2 seconds between audio plays
    last_audio_time = time.time()  # Track the last time audio was played
    
    def play_audio(text):
        audio_path = os.path.join("audio_output", f"{text}.mp3")
        if not os.path.exists(audio_path):
            tts = gTTS(text=text, lang='en')
            tts.save(audio_path)
        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        landmark_data = np.zeros(len(columns))
        left_present, right_present = 0, 0

        if results.multi_hand_landmarks:
            for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                handedness = results.multi_handedness[hand_idx].classification[0].label

                if handedness == "Left":
                    left_present = 1
                    hand_prefix = "Right"
                else:
                    right_present = 1
                    hand_prefix = "Left"

                for i, landmark in enumerate(hand_landmarks.landmark):
                    x, y, z = landmark.x, landmark.y, landmark.z
                    idx = columns.index(f"{hand_prefix}_Lmk{i}_x")
                    landmark_data[idx:idx+3] = [x, y, z]

                mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)

        landmark_data[-2] = right_present
        landmark_data[-1] = left_present

        input_data = np.array(landmark_data, dtype=np.float32).reshape(1, 128, 1)
        prediction = model.predict(input_data)
        predicted_class = np.argmax(prediction)
        predicted_confidence = np.max(prediction)  # Get the confidence of the prediction
        predicted_label = gesture_labels.get(predicted_class, "Unknown")

        # Check if the predicted label is different from the last spoken sign and meets the confidence threshold
        current_time = time.time()
        if predicted_confidence > prediction_threshold and predicted_label != last_spoken_sign and predicted_label != "Unknown":
            if current_time - last_audio_time >= audio_delay:  # Check if enough time has passed
                last_spoken_sign = predicted_label
                threading.Thread(target=play_audio, args=(predicted_label,), daemon=True).start()
                last_audio_time = current_time  # Update the last audio time

        cv2.putText(frame, f"Gesture: {predicted_label}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Sign to Audio", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Translate text to sign
def translate_text(text):
    cleaned_text = clean_text(text)
    words = cleaned_text.split()

    video_paths = [video_mapping['alphabets'].get(word) or video_mapping['words'].get(word) for word in words]
    video_paths = [path for path in video_paths if path]

    if not video_paths:
        messagebox.showerror("Error", "No sign language videos found for the input text.")
        return

    play_video(video_paths)

# Flag to stop the recording
stop_recording_flag = False

# Recognize speech and convert to text
def recognize_speech():
    global stop_recording_flag
    stop_recording_flag = False  # Reset the stop flag when starting recording
    recognizer = sr.Recognizer()

    try:
        # Specify the microphone index (replace 2 with your inbuilt microphone index)
        with sr.Microphone(device_index=0) as source:
            audio_text_box.delete("1.0", tk.END)
            audio_text_box.insert(tk.END, "Listening...\n")
            recognizer.adjust_for_ambient_noise(source)

            while not stop_recording_flag:  # Continue listening until stopped
                audio = recognizer.listen(source)

                audio_text_box.insert(tk.END, "Recognizing...\n")
                recognized_text = recognizer.recognize_google(audio)
                audio_text_box.delete("1.0", tk.END)
                audio_text_box.insert(tk.END, recognized_text)

                translate_text(recognized_text)
                break  # Stop listening after recognizing one chunk

    except sr.UnknownValueError:
        audio_text_box.insert(tk.END, "Could not understand the audio.\n")
    except sr.RequestError:
        audio_text_box.insert(tk.END, "Error with the recognition service.\n")

# Stop recording function
def stop_recording():
    global stop_recording_flag
    stop_recording_flag = True  # Set the flag to stop the recording loop

# Main menu interface
def open_main_menu():
    menu = tk.Toplevel(root)
    menu.title("Main Menu")
    menu.geometry("500x450")  # Adjusted height to fit new button

    # Background Image for Menu Window using Pillow
    menu_bg_image = Image.open("4.jpeg")  # IMAGE PLACE
    menu_bg_image = menu_bg_image.resize((500, 450), Image.Resampling.LANCZOS)
    menu_bg_image_tk = ImageTk.PhotoImage(menu_bg_image)

    menu_background_label = tk.Label(menu, image=menu_bg_image_tk)
    menu_background_label.place(x=0, y=0, relwidth=1, relheight=1)
    menu_background_label.image = menu_bg_image_tk

    tk.Label(menu, text="Choose an option:", font=("Helvetica", 14, "bold"), bg='white').pack(pady=10)
    tk.Button(menu, text="Text to Sign", command=open_text_to_sign, width=20, bg="green", fg="white", font=("Arial", 12)).pack(pady=5)
    tk.Button(menu, text="Audio to Sign", command=open_audio_to_sign, width=20, bg="blue", fg="white", font=("Arial", 12)).pack(pady=5)
    tk.Button(menu, text="Sign to Text", command=sign_to_text, width=20, bg="orange", fg="white", font=("Arial", 12)).pack(pady=5)
    tk.Button(menu, text="Sign to Audio", command=sign_to_audio, width=20, bg="purple", fg="white", font=("Arial", 12)).pack(pady=5)  
    tk.Button(menu, text="Text to Sign Malayalam", command=open_text_to_sign_malayalam, width=20, bg="brown", fg="white", font=("Arial", 12)).pack(pady=5)  # NEW OPTION
    tk.Button(menu, text="Exit", command=menu.quit, width=20, bg="red", fg="white", font=("Arial", 12)).pack(pady=5)

# Text to sign interface
def open_text_to_sign():
    text_to_sign_window = tk.Toplevel(root)
    text_to_sign_window.title("Text to Sign")
    text_to_sign_window.geometry("500x400")

    # Add background image for text to sign window using Pillow
    bg_image = Image.open("2.jpeg")
    bg_image = bg_image.resize((500, 400), Image.Resampling.LANCZOS)
    bg_image_tk = ImageTk.PhotoImage(bg_image)

    bg_label = tk.Label(text_to_sign_window, image=bg_image_tk)
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)
    bg_label.image = bg_image_tk

    tk.Label(text_to_sign_window, text="Enter text:", font=("Arial", 12, "bold")).pack(pady=5)

    input_text_box = tk.Text(text_to_sign_window, height=5, width=40)
    input_text_box.pack(pady=10)

    tk.Button(text_to_sign_window, text="Translate", command=lambda: translate_text(input_text_box.get("1.0", "end-1c")),
              bg="blue", fg="white", font=("Arial", 12)).pack(pady=5)

    tk.Button(text_to_sign_window, text="Back", command=text_to_sign_window.destroy, bg="red", fg="white", font=("Arial", 12)).pack(pady=5)

def open_text_to_sign_malayalam():
    mal_window = tk.Toplevel(root)
    mal_window.title("Text to Sign - Malayalam")
    mal_window.geometry("850x500")

    # Load Malayalam word-to-video mapping
    mapping_file = r"F:\sign\mapping_mal.json"
    if os.path.exists(mapping_file):
        with open(mapping_file, "r", encoding="utf-8") as f:
            word_video_mapping = json.load(f)
    else:
        word_video_mapping = {}

    # Malayalam Key Mapping (Inscript Layout)
    malayalam_mapping = {
        'a': ('അ', 'ആ'), 's': ('സ', 'ശ'), 'd': ('ദ', 'ധ'), 'f': ('ഫ', 'ഫ'),
        'g': ('ഗ', 'ഘ'), 'h': ('ഹ', 'ഹ'), 'j': ('ജ', 'ഝ'), 'k': ('ക', 'ഖ'),
        'l': ('ല', 'ള'), ';': ('ങ', 'ഞ'), 'z': ('ഴ', 'റ'), 'x': ('ട', 'ഠ'),
        'c': ('ച', 'ഛ'), 'v': ('വ', 'വ'), 'b': ('ബ', 'ഭ'), 'n': ('ന', 'ണ'),
        'm': ('മ', 'ം'), ',': ('യ', 'ര'), '.': ('റ', 'ഷ'), '/': ('റ', 'ശ'),
        'e': ('എ', 'ഏ'), 'r': ('ര', 'റ'), 't': ('ത', 'ഥ'), 'y': ('യ', 'യ'),
        'u': ('ഉ', 'ഊ'), 'i': ('ഇ', 'ഈ'), 'o': ('ഒ', 'ഓ'), 'p': ('പ', 'ഫ')
    }

    dependent_vowels = {
    '0': '്', '1': 'ാ', '2': 'ി', '3': 'ീ', '4': 'ു',
    '5': 'ൂ', '6': 'ൃ', '7': 'ൄ', '8': 'െ', '9': 'േ',
    '-': 'ൈ', '=': 'ൊ', '`': 'ോ'   # Added 'ോ' (Okaaram)
}

    # Text display
    text_display = tk.Text(mal_window, height=3, font=("Arial", 20))
    text_display.pack(pady=10, padx=10)
    text_display.configure(insertbackground="black", insertwidth=3)
    text_display.focus_set()

    # Frame for keyboard buttons
    keyboard_frame = tk.Frame(mal_window)
    keyboard_frame.pack()

    # Caps Lock state
    caps_lock_on = False

    def toggle_caps_lock():
        nonlocal caps_lock_on
        caps_lock_on = not caps_lock_on
        update_keys()

    def insert_character(key):
        if key == '⌫':
            text_display.delete("end-2c", "end")  # Delete last character
        elif key == '␣':
            text_display.insert(tk.END, ' ')
        else:
            if key in dependent_vowels:
                last_char = text_display.get("end-2c", "end-1c")
                if last_char.strip():
                    text_display.delete("end-2c", "end")
                    text_display.insert(tk.END, last_char + dependent_vowels[key])
                    return

            if key in malayalam_mapping:
                char = malayalam_mapping[key][1 if caps_lock_on else 0]
            else:
                char = key
            text_display.insert(tk.END, char)

    def update_keys():
        for key, btn in key_buttons.items():
            if key in malayalam_mapping:
                btn.config(text=f"{key}\n{malayalam_mapping[key][1 if caps_lock_on else 0]}")
            elif key in dependent_vowels:
                btn.config(text=f"{key}\n{dependent_vowels[key]}")

    def on_key_press(event):
        key = event.char.lower()
        if key in malayalam_mapping or key in dependent_vowels:
            insert_character(key)
        elif event.keysym == "BackSpace":
            insert_character('⌫')
        elif event.keysym == "Caps_Lock":
            toggle_caps_lock()
        elif event.keysym == "space":
            insert_character('␣')

    def show_video():
    sentence = text_display.get("1.0", tk.END).strip()
    words = sentence.split()
    found_video = False

    for word in words:
        video_path = word_video_mapping.get(word)
        if video_path and os.path.exists(video_path):
            cap = cv2.VideoCapture(video_path)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.resize(frame, (500, 400))  
                cv2.imshow("Sign Language Video", frame)
                if cv2.waitKey(25) & 0xFF == ord('q'):
                    break
            cap.release()
            found_video = True

    if not found_video:
        messagebox.showerror("Error", "No video found for any words in the sentence!")

    cv2.destroyAllWindows()

    # Keyboard layout
    key_layout = [
        '`1234567890-=',  # Added ` for 'ോ'
        'qwertyuiop',
        'asdfghjkl;',
        'zxcvbnm,./'
    ]

    key_buttons = {}
    for row_keys in key_layout:
        row_frame = tk.Frame(keyboard_frame)
        row_frame.pack()
        for key in row_keys:
            text = malayalam_mapping[key][0] if key in malayalam_mapping else dependent_vowels.get(key, key)
            btn = tk.Button(row_frame, text=f"{key}\n{text}", font=("Arial", 12), width=5, height=2,
                            command=lambda k=key: insert_character(k))
            btn.pack(side=tk.LEFT, padx=2, pady=2)
            key_buttons[key] = btn

    # Special buttons
    bottom_frame = tk.Frame(keyboard_frame)
    bottom_frame.pack(pady=5)

    caps_btn = tk.Button(bottom_frame, text="Caps Lock", font=("Arial", 12), width=10, height=2,
                         command=toggle_caps_lock)
    caps_btn.pack(side=tk.LEFT, padx=5, pady=2)

    space_btn = tk.Button(bottom_frame, text="␣ Space", font=("Arial", 12), width=20, height=2,
                          command=lambda: insert_character('␣'))
    space_btn.pack(side=tk.LEFT, padx=5, pady=2)

    backspace_btn = tk.Button(bottom_frame, text="⌫ Backspace", font=("Arial", 12), width=10, height=2,
                              command=lambda: insert_character('⌫'))
    backspace_btn.pack(side=tk.LEFT, padx=5, pady=2)

    video_btn = tk.Button(mal_window, text="TRANSLATE", font=("Arial", 14), command=show_video)
    video_btn.pack(pady=10)

    # Bind key press event
    mal_window.bind("<KeyPress>", on_key_press)

def sign_to_audio_window():
    audio_window = tk.Toplevel(root)
    audio_window.title("Sign to Audio")
    audio_window.geometry("500x400")

    # Add background image for the window using Pillow
    bg_image = Image.open("2.jpeg")  # IMAGE PLACE
    bg_image = bg_image.resize((500, 400), Image.Resampling.LANCZOS)
    bg_image_tk = ImageTk.PhotoImage(bg_image)

    bg_label = tk.Label(audio_window, image=bg_image_tk)
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)
    bg_label.image = bg_image_tk

    tk.Label(audio_window, text="Sign to Audio", font=("Helvetica", 16, "bold"), bg="white").pack(pady=20)

# Audio to sign interface
def open_audio_to_sign():
    audio_to_sign_window = tk.Toplevel(root)
    audio_to_sign_window.title("Audio to Sign")
    audio_to_sign_window.geometry("500x400")

    # Add background image for audio to sign window using Pillow
    bg_image = Image.open("2.jpeg")
    bg_image = bg_image.resize((500, 400), Image.Resampling.LANCZOS)
    bg_image_tk = ImageTk.PhotoImage(bg_image)

    bg_label = tk.Label(audio_to_sign_window, image=bg_image_tk)
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)
    bg_label.image = bg_image_tk

    tk.Label(audio_to_sign_window, text="Press 'Start Recording' and speak", font=("Arial", 12, "bold")).pack(pady=5)

    global audio_text_box
    audio_text_box = tk.Text(audio_to_sign_window, height=5, width=40)
    audio_text_box.pack(pady=10)

    tk.Button(audio_to_sign_window, text="Start Recording", command=recognize_speech, bg="blue", fg="white", font=("Arial", 12)).pack(pady=5)
    tk.Button(audio_to_sign_window, text="Stop Recording", command=stop_recording, bg="yellow", fg="black", font=("Arial", 12)).pack(pady=5)  # Stop button
    tk.Button(audio_to_sign_window, text="Back", command=audio_to_sign_window.destroy, bg="red", fg="white", font=("Arial", 12)).pack(pady=5)

# Root window configuration
root = tk.Tk()
root.title("Sign Language Translator")
root.geometry("500x400")

# Add background image for main window using Pillow
bg_image = Image.open("3.jpeg")
bg_image = bg_image.resize((500, 400), Image.Resampling.LANCZOS)
bg_image_tk = ImageTk.PhotoImage(bg_image)

bg_label = tk.Label(root, image=bg_image_tk)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)
bg_label.image = bg_image_tk

tk.Label(root, text="Welcome to Sign Language Translator", font=("Helvetica", 16, "bold"), bg="white").pack(pady=20)
tk.Button(root, text="Open Main Menu", command=open_main_menu, bg="green", fg="white", font=("Arial", 12)).pack(pady=10)
tk.Button(root, text="Exit", command=root.quit, bg="red", fg="white", font=("Arial", 12)).pack(pady=10)

root.mainloop()