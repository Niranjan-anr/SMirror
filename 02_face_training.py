import cv2
import numpy as np
from PIL import Image
import os
import json


dataset_path = 'dataset'     
trainer_path = 'trainer'     

os.makedirs(trainer_path, exist_ok=True)


labels_file = os.path.join(trainer_path, "labels.json")

if os.path.exists(labels_file):
    with open(labels_file, "r") as f:
        label_dict = json.load(f) 
else:
    label_dict = {}  


recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def getImagesAndLabels(dataset_path):
    face_samples = []
    ids = []
    current_id = max(label_dict.values(), default=0)  

    for subfolder in sorted(os.listdir(dataset_path)):
        subfolder_path = os.path.join(dataset_path, subfolder)
        if not os.path.isdir(subfolder_path):
            continue

        
        if subfolder not in label_dict:
            current_id += 1
            label_dict[subfolder] = current_id

        person_id = label_dict[subfolder]

        
        for file in os.listdir(subfolder_path):
            if not file.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            path = os.path.join(subfolder_path, file)
            img = Image.open(path).convert("L")  
            img_np = np.array(img, "uint8")

            faces = detector.detectMultiScale(img_np)
            for (x, y, w, h) in faces:
                face_samples.append(img_np[y:y+h, x:x+w])
                ids.append(person_id)

    
    with open(labels_file, "w") as f:
        json.dump(label_dict, f)

    return face_samples, ids


print("\n[INFO] Training faces. It will take a few seconds. Wait ...")
faces, ids = getImagesAndLabels(dataset_path)

if len(faces) == 0:
    print("[ERROR] No faces found. Make sure dataset contains images!")
    exit(1)

print(f"[INFO] Training model on {len(np.unique(ids))} unique people...")
recognizer.train(faces, np.array(ids, dtype=np.int32))


model_path = os.path.join(trainer_path, 'trainer.yml')
recognizer.save(model_path)
print(f"\n[INFO] {len(np.unique(ids))} unique face(s) trained. Model saved to '{model_path}'")
print(f"[INFO] Label mapping saved to '{labels_file}'")
