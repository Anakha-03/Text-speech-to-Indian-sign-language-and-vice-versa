import tkinter as tk
from tkinter import messagebox
import speech_recognition as sr

# Global variable to control listening
is_listening = False
mic_index = 2  # Set the microphone index (replace with your specific microphone index)

def start_recognition():
    """Starts the speech recognition."""
    global is_listening
    is_listening = True
    recognize_speech()

def stop_recognition():
    """Stops the speech recognition by setting is_listening to False."""
    global is_listening
    is_listening = False
    status_label.config(text="Stopped listening.")

def recognize_speech():
    """Handles speech recognition and displays the result in the text box."""
    global is_listening
    recognizer = sr.Recognizer()
    
    try:
        # Use the selected microphone (device_index=mic_index)
        with sr.Microphone(device_index=mic_index) as source:
            status_label.config(text="Adjusting for ambient noise, please wait...")
            recognizer.adjust_for_ambient_noise(source, duration=2)  # Adjust for background noise (2 seconds)
            status_label.config(text="Listening...")

            while is_listening:  # Continue listening until stopped
                audio = recognizer.listen(source)
                status_label.config(text="Recognizing...")

                try:
                    # Using Google's Speech Recognition
                    recognized_text = recognizer.recognize_google(audio)
                    text_box.delete("1.0", tk.END)  # Clear the text box before adding new text
                    text_box.insert(tk.END, recognized_text)  # Display the recognized text in the text box
                    status_label.config(text="Done")
                except sr.UnknownValueError:
                    status_label.config(text="Could not understand the audio.")
                    messagebox.showerror("Error", "Speech was unclear. Please try again.")
                    break
                except sr.RequestError:
                    status_label.config(text="Error with the recognition service.")
                    messagebox.showerror("Error", "Could not request results from the speech recognition service.")
                    break

    except Exception as e:
        status_label.config(text=f"Error: {e}")
        messagebox.showerror("Error", str(e))

# Setup Tkinter window
root = tk.Tk()
root.title("Speech to Text")
root.geometry("400x300")

# Label to display status (e.g., listening, recognizing, etc.)
status_label = tk.Label(root, text="Press 'Start' to speak", font=("Arial", 12))
status_label.pack(pady=10)

# Text box to display recognized text
text_box = tk.Text(root, height=10, width=40)
text_box.pack(pady=10)

# Button to start speech recognition
start_button = tk.Button(root, text="Start Speaking", command=start_recognition, width=20)
start_button.pack(pady=10)

# Button to stop speech recognition
stop_button = tk.Button(root, text="Stop Listening", command=stop_recognition, width=20)
stop_button.pack(pady=10)

# Run the Tkinter main loop
root.mainloop()
