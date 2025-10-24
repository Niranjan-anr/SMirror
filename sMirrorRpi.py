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
# Face Recognition Setup - RASPBERRY PI VERSION
# ======================

trainer_path = 'trainer/trainer.yml'
labels_path = 'trainer/labels.json'
new_user_dir = 'new_users'

# Initialize recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Check if trainer file exists
if os.path.exists(trainer_path):
    recognizer.read(trainer_path)
else:
    print("Warning: Trainer file not found. Please train the face recognition model first.")

# Load labels if they exist
if os.path.exists(labels_path):
    with open(labels_path, 'r') as f:
        label_dict = json.load(f)
    id_to_name = {v: k for k, v in label_dict.items()}
else:
    label_dict = {}
    id_to_name = {}

# Use Raspberry Pi camera or USB webcam
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if not os.path.exists(new_user_dir):
    os.makedirs(new_user_dir)

# Raspberry Pi camera setup
try:
    # Try using Raspberry Pi camera module
    import picamera
    from picamera.array import PiRGBArray
    use_pi_camera = True
except ImportError:
    # Fall back to USB webcam
    use_pi_camera = False

if use_pi_camera:
    # Initialize Pi Camera
    cam = picamera.PiCamera()
    cam.resolution = (640, 480)
    cam.framerate = 32
    rawCapture = PiRGBArray(cam, size=(640, 480))
else:
    # Use USB webcam
    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)

minW = 64  # Minimum face width
minH = 48  # Minimum face height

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
        
        # Make sure the window is focused for key events
        self.root.focus_set()

        # Mirror name
        self.name_label = Label(root, text="Odel, your smart robo buddy", 
                               font=("Helvetica", 28), fg="white", bg="black")
        self.name_label.pack(pady=10)

        # Time
        self.time_label = Label(root, font=("Helvetica", 48), fg="white", bg="black")
        self.time_label.pack(pady=5)

        # Date
        self.date_label = Label(root, font=("Helvetica", 20), fg="white", bg="black")
        self.date_label.pack(pady=5)

        # Logo - Use a path that works on Raspberry Pi
        self.load_logo()

        # Greeting text for new users
        self.greeting_label = Label(root, text="", font=("Helvetica", 24), 
                                   fg="cyan", bg="black")
        self.greeting_label.pack(pady=20)

        # Update time/date loop
        self.update_time()

        # Start face recognition in background
        self.running = True
        self.face_thread = threading.Thread(target=self.run_face_recognition, daemon=True)
        self.face_thread.start()

        # Escape key to exit
        self.root.bind("<Escape>", lambda e: self.close_app())
        # Also bind F11 for exiting fullscreen if needed
        self.root.bind("<F11>", lambda e: self.root.attributes('-fullscreen', 
                              not self.root.attributes('-fullscreen')))

    def load_logo(self):
        try:
            # Try multiple possible logo paths for Raspberry Pi
            possible_paths = [
                "/home/pi/logo.png",
                "./logo.png",
                "logo.png",
                "/opt/odel_mirror/logo.png"
            ]
            
            logo_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    logo_path = path
                    break
            
            if logo_path:
                img = Image.open(logo_path)
                
                # Resize for display
                base_width = 300
                w_percent = base_width / float(img.size[0])
                h_size = int(float(img.size[1]) * float(w_percent))
                img = img.resize((base_width, h_size), Image.LANCZOS)
                
                self.logo_img = ImageTk.PhotoImage(img)

                self.logo_label = tk.Label(self.root, image=self.logo_img, 
                                         bg="black", cursor="hand2")
                self.logo_label.pack(pady=20)

                # Clickable logo → open website
                self.logo_label.bind("<Button-1>", 
                                   lambda e: webbrowser.open("https://spidervella.com/"))
            else:
                print("Logo not found in any of the expected locations")
                
        except Exception as e:
            print(f"Error loading logo: {e}")

    def update_time(self):
        now = datetime.datetime.now()
        self.time_label.config(text=now.strftime("%H:%M:%S"))
        self.date_label.config(text=now.strftime("%A, %d %B %Y"))
        self.root.after(1000, self.update_time)

    def run_face_recognition(self):
        global last_unknown_time, unknown_saved

        if use_pi_camera:
            # Pi camera processing loop
            for frame in cam.capture_continuous(rawCapture, format="bgr", use_video_port=True):
                if not self.running:
                    break
                    
                img = frame.array
                self.process_frame(img)
                rawCapture.truncate(0)
        else:
            # USB webcam processing loop
            while self.running:
                ret, img = cam.read()
                if not ret:
                    continue
                self.process_frame(img)
                time.sleep(0.1)

    def process_frame(self, img):
        global last_unknown_time, unknown_saved
        
        gray = cv2.cvtColor(cv2.flip(img, 1), cv2.COLOR_BGR2GRAY)

        faces = faceCascade.detectMultiScale(
            gray,
            scaleFactor=1.1,  # Slightly lower for better detection on Pi
            minNeighbors=5,
            minSize=(minW, minH),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        person_detected = False
        
        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            
            # Only try recognition if we have a trained model
            if os.path.exists(trainer_path):
                id, confidence = recognizer.predict(roi_gray)

                if confidence < 70:  # Confidence threshold
                    name = id_to_name.get(id, "Unknown")
                    self.update_greeting(f"Welcome back, {name}!")
                    last_unknown_time = None
                    unknown_saved = False
                else:
                    name = "Unknown"
                    self.handle_unknown_face(roi_gray)
            else:
                # No trained model - treat everyone as unknown
                self.handle_unknown_face(roi_gray)

            person_detected = True

        if not person_detected:
            self.update_greeting("")

    def handle_unknown_face(self, roi_gray):
        global last_unknown_time, unknown_saved
        
        if last_unknown_time is None:
            last_unknown_time = time.time()
            unknown_saved = False
            self.update_greeting("Hello! How can I help YOU")

        elif not unknown_saved and time.time() - last_unknown_time >= 2:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = os.path.join(new_user_dir, f"unknown_{timestamp}.jpg")
            cv2.imwrite(filename, roi_gray)
            unknown_saved = True

    def update_greeting(self, text):
        # Use thread-safe GUI updates
        if self.running:
            self.root.after(0, lambda: self.greeting_label.config(text=text))

    def close_app(self):
        self.running = False
        if not use_pi_camera:
            cam.release()
        cv2.destroyAllWindows()
        self.root.destroy()


# ======================
# Main Entry Point
# ======================

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartMirror(root)
    
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.close_app()
