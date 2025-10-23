import tkinter as tk
from tkinter import Label, Frame
from PIL import Image, ImageTk
import time
import datetime
import webbrowser
import threading
import cv2
import numpy as np
import os
import json
import pyttsx3
import speech_recognition as sr
from difflib import get_close_matches

# ======================
# Face Recognition Setup
# ======================

# Initialize face recognition components
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    trainer_path = 'trainer/trainer.yml'
    labels_path = 'trainer/labels.json'
    
    if os.path.exists(trainer_path) and os.path.exists(labels_path):
        recognizer.read(trainer_path)
        with open(labels_path, 'r') as f:
            label_dict = json.load(f)
        id_to_name = {v: k for k, v in label_dict.items()}
    else:
        id_to_name = {}
        print("Face recognition files not found. Starting without face recognition.")
        
except Exception as e:
    print(f"Face recognition init error: {e}")
    id_to_name = {}

faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
new_user_dir = 'new_users'

if not os.path.exists(new_user_dir):
    os.makedirs(new_user_dir)

# Initialize camera
try:
    cam = cv2.VideoCapture(0)
    cam.set(3, 640)
    cam.set(4, 480)
    minW = 0.1 * cam.get(3)
    minH = 0.1 * cam.get(4)
except Exception as e:
    print(f"Camera init error: {e}")
    cam = None

last_unknown_time = None
unknown_saved = False

# ======================
# Odel Office Bot Class
# ======================

DISPLAY_DELAY_MS = 2500  # 2.5 seconds display time
SPEECH_RATE = 200  # Increased speech rate

class OdelOfficeBot:
    def __init__(self, root):
        self.root = root
        self.root.title("Odel Office Assistant")
        self.root.configure(bg="#1a1a1a")  # Dark gray background
        self.root.attributes('-fullscreen', True)

        # Main container with better layout
        self.main_frame = Frame(root, bg="#1a1a1a")
        self.main_frame.pack(expand=True, fill='both', padx=50, pady=20)

        # Header section
        self.header_frame = Frame(self.main_frame, bg="#1a1a1a")
        self.header_frame.pack(fill='x', pady=(0, 20))

        # Bot name with better styling
        self.name_label = Label(self.header_frame, text="ODEL", font=("Arial", 36, "bold"), 
                               fg="#00ffcc", bg="#1a1a1a")
        self.name_label.pack(side='left')

        # Time and date with better styling
        self.time_date_frame = Frame(self.header_frame, bg="#1a1a1a")
        self.time_date_frame.pack(side='right')
        
        self.time_label = Label(self.time_date_frame, font=("Arial", 24, "bold"), 
                               fg="#ffffff", bg="#1a1a1a")
        self.time_label.pack(anchor='e')
        
        self.date_label = Label(self.time_date_frame, font=("Arial", 14), 
                               fg="#cccccc", bg="#1a1a1a")
        self.date_label.pack(anchor='e')

        # Content area
        self.content_frame = Frame(self.main_frame, bg="#1a1a1a")
        self.content_frame.pack(expand=True, fill='both')

        # Left side - Logo and user info
        self.left_frame = Frame(self.content_frame, bg="#1a1a1a")
        self.left_frame.pack(side='left', fill='y', padx=(0, 50))

        # Logo
        self.load_logo()

        # User greeting section
        self.user_frame = Frame(self.left_frame, bg="#1a1a1a", relief='ridge', bd=1)
        self.user_frame.pack(fill='x', pady=(20, 0))
        
        self.user_title = Label(self.user_frame, text="USER STATUS", font=("Arial", 12, "bold"), 
                               fg="#00ffcc", bg="#1a1a1a")
        self.user_title.pack(pady=(10, 5))
        
        self.greeting_label = Label(self.user_frame, text="No user detected", 
                                   font=("Arial", 16), fg="#ffffff", bg="#1a1a1a")
        self.greeting_label.pack(pady=(5, 15))

        # Right side - Conversation area
        self.right_frame = Frame(self.content_frame, bg="#1a1a1a")
        self.right_frame.pack(side='right', expand=True, fill='both')

        # Conversation display with better styling
        self.conversation_frame = Frame(self.right_frame, bg="#2a2a2a", relief='sunken', bd=2)
        self.conversation_frame.pack(expand=True, fill='both', pady=(0, 20))
        
        self.subtitle_label = Label(self.conversation_frame, text="Ready to assist...", 
                                   font=("Arial", 18), fg="#00ffcc", bg="#2a2a2a", 
                                   wraplength=600, justify='left', height=8)
        self.subtitle_label.pack(expand=True, fill='both', padx=20, pady=20)

        # Status bar at bottom
        self.status_frame = Frame(self.right_frame, bg="#1a1a1a")
        self.status_frame.pack(fill='x')
        
        self.listening_label = Label(self.status_frame, text="", font=("Arial", 12, "italic"), 
                                    fg="#ffff00", bg="#1a1a1a")
        self.listening_label.pack(side='left')
        
        self.status_label = Label(self.status_frame, text="System Ready", font=("Arial", 10), 
                                 fg="#888888", bg="#1a1a1a")
        self.status_label.pack(side='right')

        # TTS setup
        self.tts = pyttsx3.init()
        self.tts_lock = threading.Lock()
        try:
            self.tts.setProperty('rate', SPEECH_RATE)
            voices = self.tts.getProperty('voices')
            if len(voices) > 1:
                self.tts.setProperty('voice', voices[1].id)  # Female voice if available
        except Exception as e:
            print(f'TTS setup error: {e}')

        # Speech recognizer setup
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.listening = False

        # Conversation state
        self.current_state = 'initial'
        self.selected_course = None
        self.current_user = None
        self.user_type = None
        self.conversation_active = False

        # Course data
        self.courses = {
            'cyber security': {
                'keywords': ['cyber', 'security', 'hacking', 'cybersecurity'],
                'description': 'Network security, ethical hacking, and defensive practices. Learn to protect systems from cyber threats.'
            },
            'ai engineering': {
                'keywords': ['ai', 'artificial', 'intelligence', 'machine learning'],
                'description': 'Building AI models with TensorFlow and PyTorch. Master neural networks and deep learning.'
            },
            'data science': {
                'keywords': ['data', 'science', 'ml', 'analytics', 'analysis'],
                'description': 'Python, statistics, and machine learning for insights. Transform data into business value.'
            },
            'web development': {
                'keywords': ['web', 'html', 'css', 'javascript', 'website'],
                'description': 'Frontend and backend web development. Build modern responsive web applications.'
            }
        }

        # Precompute flat keywords -> course mapping
        self.keyword_to_course = {}
        for course, meta in self.courses.items():
            for kw in meta['keywords']:
                self.keyword_to_course[kw] = course

        # Prevent overlapping operations
        self.operation_lock = threading.Lock()

        # Update time/date loop
        self.update_time()

        # Start face recognition in background
        self.running = True
        if cam:
            self.face_thread = threading.Thread(target=self.run_face_recognition, daemon=True)
            self.face_thread.start()
        else:
            self.set_status("Camera not available - running in demo mode")
            # Start demo mode for unknown user
            self.root.after(2000, self.demo_start)

        # Escape key to exit
        self.root.bind("<Escape>", lambda e: self.close_app())

    def demo_start(self):
        """Start demo mode when camera is not available"""
        self.user_type = 'unknown'
        self.greet_unknown_user()

    def load_logo(self):
        try:
            # Try multiple possible logo paths
            possible_paths = [
                r"C:\My Work\Practice\SmarterMirror\logo.png",
                "logo.png",
                "assets/logo.png",
                "images/logo.png"
            ]
            
            logo_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    logo_path = path
                    break
            
            if logo_path:
                img = Image.open(logo_path)
                img = img.resize((200, 200), Image.Resampling.LANCZOS)
                self.logo_img = ImageTk.PhotoImage(img)

                self.logo_label = tk.Label(self.left_frame, image=self.logo_img, bg="#1a1a1a", 
                                         cursor="hand2")
                self.logo_label.pack(pady=(0, 20))
                self.logo_label.bind("<Button-1>", lambda e: webbrowser.open("https://spidervella.com/"))
            else:
                # Create a placeholder logo
                self.create_placeholder_logo()
                
        except Exception as e:
            print(f"Error loading logo: {e}")
            self.create_placeholder_logo()

    def create_placeholder_logo(self):
        """Create a placeholder logo if real logo isn't found"""
        placeholder = tk.Label(self.left_frame, text="ODEL\nLOGO", 
                              font=("Arial", 16, "bold"), fg="#00ffcc", bg="#1a1a1a",
                              width=15, height=8, relief='ridge', bd=2)
        placeholder.pack(pady=(0, 20))

    def update_time(self):
        now = datetime.datetime.now()
        self.time_label.config(text=now.strftime("%I:%M:%S %p"))
        self.date_label.config(text=now.strftime("%A, %B %d, %Y"))
        self.root.after(1000, self.update_time)

    # ---------------------- UI helpers ----------------------
    def set_subtitle(self, text):
        self.subtitle_label.config(text=text)

    def set_listening_indicator(self, on=False):
        self.listening_label.config(text='🎤 LISTENING...' if on else '')

    def set_status(self, text):
        self.status_label.config(text=text)

    def update_greeting(self, text):
        self.greeting_label.config(text=text)
        # Update colors based on user type
        if "Welcome back" in text or "Hello" in text and "Unknown" not in text:
            self.greeting_label.config(fg="#00ff00")  # Green for known users
        else:
            self.greeting_label.config(fg="#ffff00")  # Yellow for unknown users

    # ---------------------- TTS ----------------------
    def speak_and_hold(self, text, hold_ms=DISPLAY_DELAY_MS, after_callback=None):
        """Speak the text and keep it on screen for hold_ms milliseconds."""
        def worker():
            with self.operation_lock:
                # Update UI on main thread
                self.root.after(0, lambda: self.set_subtitle(text))
                self.root.after(0, lambda: self.set_status('Speaking...'))
                
                # Speak synchronously in this thread
                try:
                    with self.tts_lock:
                        self.tts.say(text)
                        self.tts.runAndWait()
                except Exception as e:
                    print('TTS error:', e)
                    # If TTS fails, still proceed with the flow
                    self.root.after(1000, lambda: None)

                # Schedule callback after hold time
                if after_callback:
                    self.root.after(hold_ms, after_callback)

        threading.Thread(target=worker, daemon=True).start()

    # ---------------------- Speech Recognition ----------------------
    def listen_once(self, timeout=7, phrase_time_limit=7, on_result=None, on_error=None):
        """Listen and call on_result(text) on success."""
        if self.listening:
            return
        self.listening = True
        self.set_listening_indicator(True)
        self.set_status('Listening for response...')

        def worker():
            try:
                with self.microphone as source:
                    self.recognizer.adjust_for_ambient_noise(source, duration=0.8)
                    self.set_status('Speak now...')
                    audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                    try:
                        text = self.recognizer.recognize_google(audio)
                        text = text.lower()
                        print(f'Recognized: "{text}"')
                        self.root.after(0, lambda: on_result(text) if on_result else None)
                    except sr.UnknownValueError:
                        print('Speech not understood')
                        self.root.after(0, lambda: on_error('unknown') if on_error else None)
                    except sr.RequestError as e:
                        print('API/Request error', e)
                        self.root.after(0, lambda: on_error('request_error') if on_error else None)
            except sr.WaitTimeoutError:
                print('Wait timeout')
                self.root.after(0, lambda: on_error('timeout') if on_error else None)
            except OSError as e:
                print('Microphone/OSError', e)
                self.root.after(0, lambda: on_error('mic_error') if on_error else None)
            except Exception as e:
                print('Unexpected listen error', e)
                self.root.after(0, lambda: on_error('error') if on_error else None)
            finally:
                self.listening = False
                self.root.after(0, lambda: self.set_listening_indicator(False))
                self.root.after(0, lambda: self.set_status('Ready'))

        threading.Thread(target=worker, daemon=True).start()

    # ---------------------- Face Recognition ----------------------
    def run_face_recognition(self):
        global last_unknown_time, unknown_saved

        while self.running and cam:
            ret, img = cam.read()
            if not ret:
                time.sleep(0.1)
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
                
                if id_to_name:  # Only try recognition if we have trained data
                    id, confidence = recognizer.predict(roi_gray)
                    
                    if confidence < 70:
                        name = id_to_name.get(id, "Unknown")
                        self.current_user = name
                        self.user_type = 'known'
                        # Display greeting but don't speak for known users
                        self.root.after(0, lambda: self.update_greeting(f"Welcome back, {name}!"))
                        last_unknown_time = None
                        unknown_saved = False
                        
                        # If we were in conversation with unknown user, stop it
                        if self.conversation_active and self.user_type == 'unknown':
                            self.conversation_active = False
                            self.set_subtitle(f"Hello {name}! (Known user)")
                    else:
                        self.handle_unknown_user(roi_gray)
                else:
                    # No trained faces, treat everyone as unknown
                    self.handle_unknown_user(roi_gray)

                person_detected = True
                break  # Only handle first face

            if not person_detected:
                self.root.after(0, lambda: self.update_greeting("No user detected"))
                self.current_user = None
                self.user_type = None
                self.conversation_active = False

            time.sleep(0.5)  # Reduced frequency to save CPU

    def handle_unknown_user(self, roi_gray):
        global last_unknown_time, unknown_saved
        
        self.current_user = None
        self.user_type = 'unknown'
        
        if last_unknown_time is None:
            last_unknown_time = time.time()
            unknown_saved = False
            # For unknown users, speak and start conversation
            if not self.conversation_active:
                self.conversation_active = True
                self.root.after(0, self.greet_unknown_user)

        elif not unknown_saved and time.time() - last_unknown_time >= 3:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = os.path.join(new_user_dir, f"unknown_{timestamp}.jpg")
            cv2.imwrite(filename, roi_gray)
            unknown_saved = True

    def greet_unknown_user(self):
        """Greet unknown user and start conversation flow"""
        if not self.conversation_active:
            return
            
        greeting = self._time_based_greeting()
        text = f"{greeting}! I am Odel. What are you looking for today?"
        
        def after_greeting():
            self.set_status("Presenting options...")
            self.present_main_options()
            
        self.update_greeting("New Visitor - How can I help?")
        self.speak_and_hold(text, hold_ms=DISPLAY_DELAY_MS, after_callback=after_greeting)

    # ---------------------- Conversation Flow ----------------------
    def present_main_options(self):
        if not self.conversation_active:
            return
            
        options = "I can help you with:\n• Courses Information\n• HR Department\n• Office Directions\n• General Assistance\n\nPlease say what you need help with."
        
        def after_options():
            self.current_state = 'awaiting_main'
            self.listen_once(on_result=self._on_main_choice, on_error=self._on_listen_error)
            
        self.speak_and_hold(options, hold_ms=DISPLAY_DELAY_MS, after_callback=after_options)

    def _on_main_choice(self, text):
        print(f"Main choice received: {text}")
        
        if any(word in text for word in ['course', 'learn', 'training', 'study', 'education']):
            self.show_courses()
        elif any(word in text for word in ['hr', 'human resource', 'meet hr', 'hr department']):
            self.handle_hr_inquiry()
        elif any(word in text for word in ['direction', 'location', 'where', 'office', 'place']):
            self.handle_directions()
        elif any(word in text for word in ['help', 'assistance', 'support', 'what can you do']):
            self.present_main_options()
        else:
            self.speak_and_hold("I'm not sure what you need. Let me show you the main options again.", 
                              hold_ms=DISPLAY_DELAY_MS, 
                              after_callback=lambda: self.present_main_options())

    def handle_hr_inquiry(self):
        response = "The HR office is on the second floor. They handle recruitment, employee relations, and benefits. Would you like specific directions or to contact someone?"
        
        def after_hr():
            self.listen_once(on_result=self._on_hr_followup, on_error=self._on_listen_error)
            
        self.speak_and_hold(response, hold_ms=DISPLAY_DELAY_MS, after_callback=after_hr)

    def _on_hr_followup(self, text):
        if any(word in text for word in ['yes', 'direction', 'where', 'location', 'how to reach']):
            directions = "Take the elevator to the second floor, turn left, and it's the first door on your right. The HR office has blue signage."
            self.speak_and_hold(directions, hold_ms=DISPLAY_DELAY_MS, after_callback=lambda: self._end_or_repeat())
        elif any(word in text for word in ['contact', 'email', 'phone', 'call', 'number']):
            contact = "You can contact HR at hr@company.com or call extension 456. Office hours are 9 AM to 6 PM, Monday through Friday."
            self.speak_and_hold(contact, hold_ms=DISPLAY_DELAY_MS, after_callback=lambda: self._end_or_repeat())
        else:
            self.speak_and_hold("Okay, let me know if you need anything else from HR.", 
                              hold_ms=DISPLAY_DELAY_MS, 
                              after_callback=lambda: self._end_or_repeat())

    def handle_directions(self):
        directions = """Our main office is on the 3rd floor. 
Reception is straight ahead from the elevators. 
Conference rooms are to the left, and workstations to the right. 
Restrooms are located near the elevator lobby on each floor."""
        self.speak_and_hold(directions, hold_ms=DISPLAY_DELAY_MS, after_callback=lambda: self._end_or_repeat())

    def show_courses(self):
        courses_list = "We offer these courses:\n• Cyber Security\n• AI Engineering\n• Data Science\n• Web Development"
        
        def after_list():
            ask = "Which course would you like to know more about?"
            def after_ask():
                self.current_state = 'awaiting_course'
                self.listen_once(on_result=self._on_course_choice, on_error=self._on_listen_error)
            self.speak_and_hold(ask, hold_ms=DISPLAY_DELAY_MS, after_callback=after_ask)
            
        self.speak_and_hold(courses_list, hold_ms=DISPLAY_DELAY_MS, after_callback=after_list)

    def _on_course_choice(self, text):
        mapped = self.map_query_to_course(text)
        if mapped:
            self.selected_course = mapped
            desc = self.courses[mapped]['description']
            options = f"{mapped.title()}:\n{desc}\n\nWhat would you like to know?\n• Registration\n• Current Trends\n• Career Opportunities"
            
            def after_opts():
                self.current_state = 'course_options'
                self.listen_once(on_result=self._on_course_option_selected, on_error=self._on_listen_error)
                
            self.speak_and_hold(options, hold_ms=DISPLAY_DELAY_MS, after_callback=after_opts)
        else:
            self.speak_and_hold("I didn't catch that course. Please say cyber security, AI engineering, data science, or web development.", 
                              hold_ms=DISPLAY_DELAY_MS, 
                              after_callback=lambda: self.show_courses())

    def map_query_to_course(self, query):
        tokens = [t.strip('.,!?') for t in query.split()]
        for t in tokens:
            if t in self.keyword_to_course:
                return self.keyword_to_course[t]
        for course in self.courses:
            if course in query:
                return course
        candidates = list(self.courses.keys())
        close = get_close_matches(query, candidates, n=1, cutoff=0.3)
        return close[0] if close else None

    def _on_course_option_selected(self, text):
        if any(word in text for word in ['register', 'sign up', 'join', 'admission', 'enroll']):
            self.handle_registration()
        elif any(word in text for word in ['trend', 'latest', 'new', 'update', 'current']):
            trends = {
                'cyber security': "Current trends include zero-trust architecture, AI-powered threat detection, and cloud security automation.",
                'ai engineering': "Latest trends feature transformer models, federated learning, and ethical AI development practices.",
                'data science': "Emerging trends are MLOps, automated machine learning, and real-time analytics with streaming data.",
                'web development': "Current trends include Jamstack architecture, serverless computing, and progressive web apps."
            }
            response = trends.get(self.selected_course, "This field is rapidly evolving with new developments regularly.")
            self.speak_and_hold(response, hold_ms=DISPLAY_DELAY_MS, after_callback=lambda: self._end_or_repeat())
        elif any(word in text for word in ['career', 'opportunity', 'job', 'market', 'salary']):
            opportunities = {
                'cyber security': "High demand with 6-figure salaries. Roles include security analyst, penetration tester, and security architect.",
                'ai engineering': "Excellent opportunities in tech companies. Roles include ML engineer, AI researcher, and data scientist.",
                'data science': "Strong market demand across industries. Roles include data analyst, business intelligence, and machine learning engineer.",
                'web development': "Consistent demand with remote opportunities. Roles include frontend, backend, and full-stack developer."
            }
            response = opportunities.get(self.selected_course, "Good career prospects with competitive compensation.")
            self.speak_and_hold(response, hold_ms=DISPLAY_DELAY_MS, after_callback=lambda: self._end_or_repeat())
        else:
            self.speak_and_hold("Please choose registration, trends, or career opportunities.", 
                              hold_ms=DISPLAY_DELAY_MS, 
                              after_callback=lambda: self.listen_once(on_result=self._on_course_option_selected, on_error=self._on_listen_error))

    def handle_registration(self):
        self.speak_and_hold("For registration, I'll need your name and contact information. Please say your full name followed by your email address.", 
                          hold_ms=DISPLAY_DELAY_MS, 
                          after_callback=lambda: self.listen_once(on_result=self._on_registration_info, on_error=self._on_listen_error))

    def _on_registration_info(self, text):
        try:
            with open('registrations.txt', 'a', encoding='utf-8') as f:
                f.write(f"Time: {datetime.datetime.now()} | Course: {self.selected_course} | Info: {text}\n")
            self.speak_and_hold('Thank you! Your information has been saved. Our education counselor will contact you within 24 hours.', 
                              hold_ms=DISPLAY_DELAY_MS, 
                              after_callback=lambda: self._end_or_repeat())
        except Exception as e:
            print('Save error:', e)
            self.speak_and_hold('Thank you for your interest! Please visit our website or front desk for registration.', 
                              hold_ms=DISPLAY_DELAY_MS, 
                              after_callback=lambda: self._end_or_repeat())

    def _end_or_repeat(self):
        def after():
            self.listen_once(on_result=self._on_final_choice, on_error=self._on_listen_error)
        self.speak_and_hold('Is there anything else I can help you with? Please say yes or no.', 
                          hold_ms=DISPLAY_DELAY_MS, 
                          after_callback=after)

    def _on_final_choice(self, text):
        if any(word in text for word in ['yes', 'yeah', 'sure', 'more', 'another']):
            self.present_main_options()
        else:
            self.speak_and_hold('Alright! Have a wonderful day. Feel free to ask if you need anything else. Goodbye!', 
                              hold_ms=DISPLAY_DELAY_MS)
            self.conversation_active = False

    def _on_listen_error(self, error_type):
        error_messages = {
            'unknown': "I didn't catch that. Please speak clearly.",
            'timeout': "I didn't hear anything. Let's try again.",
            'mic_error': "Microphone issue detected. Please check your audio device.",
            'error': "There was a listening error. Please try again."
        }
        message = error_messages.get(error_type, "Please try speaking again.")
        self.speak_and_hold(message, hold_ms=DISPLAY_DELAY_MS, after_callback=lambda: self.present_main_options())

    # ---------------------- Utilities ----------------------
    def _time_based_greeting(self):
        h = datetime.datetime.now().hour
        if h < 12:
            return 'Good morning'
        elif h < 17:
            return 'Good afternoon'
        else:
            return 'Good evening'

    def close_app(self):
        self.running = False
        if cam:
            cam.release()
        self.root.destroy()

# ======================
# Main Entry Point
# ======================

if __name__ == "__main__":
    root = tk.Tk()
    app = OdelOfficeBot(root)
    root.mainloop()
