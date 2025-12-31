# utils/detection.py

import cv2

# Load pre-trained model (use MobileNet SSD here for simplicity)
net = cv2.dnn.readNetFromCaffe(
    "models/MobileNetSSD_deploy.prototxt",
    "models/MobileNetSSD_deploy.caffemodel"
)

# Class ID for 'person' in MobileNet SSD
PERSON_CLASS_ID = 15

def detect_people(frame, net):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    people_boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        class_id = int(detections[0, 0, i, 1])
        if confidence > 0.3 and class_id == 15:  # person
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (x1, y1, x2, y2) = box.astype("int")
            people_boxes.append((x1, y1, x2, y2))

    return people_boxes
