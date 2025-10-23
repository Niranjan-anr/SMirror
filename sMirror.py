import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk
import time
import datetime
import webbrowser
import threading
import cv2
import numpy as np
import os
import json

# ======================
# Face Recognition Setup
# ======================

trainer_path = 'trainer/trainer.yml'
labels_path = 'trainer/labels.json'
new_user_dir = 'new_users'

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(trainer_path)

with open(labels_path, 'r') as f:
    label_dict = json.load(f)

id_to_name = {v: k for k, v in label_dict.items()}
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if not os.path.exists(new_user_dir):
    os.makedirs(new_user_dir)

cam = cv2.VideoCapture(0)
cam.set(3, 640)
cam.set(4, 480)

minW = 0.1 * cam.get(3)
minH = 0.1 * cam.get(4)

last_unknown_time = None
unknown_saved = False

# ======================
# Smart Mirror GUI Class
# ======================

class SmartMirror:
    def __init__(self, root):
        self.root = root
        self.root.title("Odel Smart Mirror")
        self.root.configure(bg="black")
        self.root.attributes('-fullscreen', True)

        # Mirror name
        self.name_label = Label(root, text="Odel, your smart robo buddy", font=("Helvetica", 28), fg="white", bg="black")
        self.name_label.pack(pady=10)

        # Time
        self.time_label = Label(root, font=("Helvetica", 48), fg="white", bg="black")
        self.time_label.pack(pady=5)

        # Date
        self.date_label = Label(root, font=("Helvetica", 20), fg="white", bg="black")
        self.date_label.pack(pady=5)

        # Logo
        self.load_logo()

        # Greeting text for new users
        self.greeting_label = Label(root, text="", font=("Helvetica", 24), fg="cyan", bg="black")
        self.greeting_label.pack(pady=20)

        # Update time/date loop
        self.update_time()

        # Start face recognition in background
        self.running = True
        self.face_thread = threading.Thread(target=self.run_face_recognition, daemon=True)
        self.face_thread.start()

        # Escape key to exit
        self.root.bind("<Escape>", lambda e: self.close_app())

    def load_logo(self):
        try:
            company_logo = r"C:\My Work\Practice\SmarterMirror\logo.png"  # Change if needed
            img = Image.open(company_logo)

            # Handle Pillow 10+ compatibility
            try:
                resample = Image.Resampling.LANCZOS
            except AttributeError:
                resample = Image.ANTIALIAS

            img = img.resize((300, 300), resample)
            self.logo_img = ImageTk.PhotoImage(img)

            self.logo_label = tk.Label(self.root, image=self.logo_img, bg="black", cursor="hand2")
            self.logo_label.pack(pady=20)

            # Clickable logo → open website
            self.logo_label.bind("<Button-1>", lambda e: webbrowser.open("https://spidervella.com/"))

        except Exception as e:
            print(f"Error loading logo: {e}")

    def update_time(self):
        now = datetime.datetime.now()
        self.time_label.config(text=now.strftime("%H:%M:%S"))
        self.date_label.config(text=now.strftime("%A, %d %B %Y"))
        self.root.after(1000, self.update_time)

    def run_face_recognition(self):
        global last_unknown_time, unknown_saved

        while self.running:
            ret, img = cam.read()
            if not ret:
                continue
            gray = cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2GRAY)

            faces = faceCascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(int(minW), int(minH))
            )

            person_detected = False
            for (x, y, w, h) in faces:
                roi_gray = gray[y:y + h, x:x + w]
                id, confidence = recognizer.predict(roi_gray)

                if confidence < 70:
                    name = id_to_name.get(id, "Unknown")
                    self.update_greeting(f"Welcome back, {name}!")
                    last_unknown_time = None
                    unknown_saved = False
                else:
                    name = "Unknown"
                    if last_unknown_time is None:
                        last_unknown_time = time.time()
                        unknown_saved = False
                        self.update_greeting("Hello! How can I help YOU")

                    elif not unknown_saved and time.time() - last_unknown_time >= 2:
                        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                        filename = os.path.join(new_user_dir, f"unknown_{timestamp}.jpg")
                        cv2.imwrite(filename, roi_gray)
                        unknown_saved = True

                person_detected = True

            if not person_detected:
                self.update_greeting("")

            time.sleep(0.1)

    def update_greeting(self, text):
        self.greeting_label.config(text=text)

    def close_app(self):
        self.running = False
        cam.release()
        self.root.destroy()


# ======================
# Main Entry Point
# ======================

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartMirror(root)
    root.mainloop()
