import cv2
import os

dataset_dir = "dataset"
if not os.path.exists(dataset_dir):
    os.makedirs(dataset_dir)

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cam = cv2.VideoCapture(0)
cam.set(3, 640)  
cam.set(4, 480)  

face_id = input('\nEnter user name and press <return>: ')
print("\n[INFO] Initializing face capture. Look at the camera...")

count = 0

try:
    while True:
        ret, img = cam.read()
        if not ret:
            print("[ERROR] Failed to capture image")
            break

        img = cv2.flip(img, 1)  
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        full_path = os.path.join(dataset_dir, face_id)

        # Create the subfolder (and parent folders if they don't exist)
        os.makedirs(full_path, exist_ok=True) 

        
        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y + h, x:x + w]
            filename = f"{dataset_dir}/{face_id}/{count}.jpg"
            cv2.imwrite(filename, face_img)

            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            print(f"[INFO] Captured image {count}")
            cv2.imshow('Face Capture', img)

        k = cv2.waitKey(100) & 0xff
        if k == 27:  
            print("[INFO] ESC pressed. Exiting...")
            break
        elif count >= 30:  
            print("[INFO] Successfully captured 30 face images. Exiting...")
            break

except KeyboardInterrupt:
    print("\n[INFO] Interrupted by user. Exiting...")

finally:
    cam.release()
    cv2.destroyAllWindows()
