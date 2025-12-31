import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from utils.distance import find_violations, get_centroid, euclidean_distance, track_nearest_neighbors
import torch
import time
import os

# Ensure output directory exists
os.makedirs("output", exist_ok=True)
start = time.time()

# Device setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Running on: {device}")
if device == 'cuda':
    print("GPU Name:", torch.cuda.get_device_name(0))

# Load YOLOv8 model on the correct device
model = YOLO("yolov8n.pt").to(device)

# Initialize DeepSORT
tracker = DeepSort(max_age=30)

# ==== VIDEO INPUT SELECTION ====
cap = cv2.VideoCapture("place the file name here")
# cap = cv2.VideoCapture(0)  # Uncomment for live webcam

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Create output writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output/output_yolo.avi', fourcc, fps, (width, height))

# Initialize logs
avg_proximity_per_frame = []
time_axis = []
frame_count = 0
neighbor_log = []
all_centroids = []  # For risk zone heatmap

# NEW: For violations vs time & risk scoring
violations_per_frame = []
total_people_detected = 0
total_violations_detected = 0
enable_heatmap_overlay = True  # Toggle live overlay

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    results = model(frame)[0]
    detections = []

    for r in results.boxes.data.tolist():
        x1, y1, x2, y2, score, class_id = r
        if int(class_id) == 0 and score > 0.3:
            w = x2 - x1
            h = y2 - y1
            detections.append(([x1, y1, w, h], float(score), 'person'))

    tracks = tracker.update_tracks(detections, frame=frame)

    boxes = []
    track_ids = []

    for track in tracks:
        if not track.is_confirmed() or track.time_since_update > 1:
            continue
        x1, y1, x2, y2 = map(int, track.to_tlbr())
        boxes.append((x1, y1, x2, y2))
        track_ids.append(track.track_id)

    violations, centroids, violating_pairs = find_violations(boxes, min_distance=75)
    all_centroids.extend(centroids)

    # Track nearest neighbors
    nearest_neighbors = track_nearest_neighbors(centroids)
    for idx, neighbors in nearest_neighbors.items():
        person_id = track_ids[idx]
        row = [frame_count, person_id]
        for n_idx, dist in neighbors:
            row.extend([track_ids[n_idx], round(dist, 2)])
        while len(row) < 8:
            row.extend(['', ''])
        neighbor_log.append(row)

    # Calculate average proximity
    frame_distances = [sum([dist for (_, dist) in neighbors]) / len(neighbors)
                       for neighbors in nearest_neighbors.values() if neighbors]
    avg_prox = sum(frame_distances) / len(frame_distances) if frame_distances else 0

    avg_proximity_per_frame.append(avg_prox)
    time_axis.append(frame_count)

    # NEW: Track violations for graph & scoring
    total_people_detected += len(boxes)
    total_violations_detected += len(violations)
    violations_per_frame.append(len(violations))

    # Draw boxes
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        color = (0, 255, 0)
        if idx in violations:
            color = (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'ID: {track_ids[idx]}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    for (i, j) in violating_pairs:
        cv2.line(frame, centroids[i], centroids[j], (0, 0, 255), 2)

    # NEW: Live heatmap overlay
    if enable_heatmap_overlay and all_centroids:
        heatmap_live = np.zeros((height, width), dtype=np.float32)
        for (x, y) in all_centroids:
            if 0 <= x < width and 0 <= y < height:
                heatmap_live[y, x] += 1
        heatmap_live = cv2.GaussianBlur(heatmap_live, (51, 51), 0)
        heatmap_norm = cv2.normalize(heatmap_live, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_colored = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
        frame = cv2.addWeighted(frame, 0.7, heatmap_colored, 0.3, 0)

    out.write(frame)
    cv2.imshow("YOLOv8 + DeepSORT", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# Save nearest neighbor log
with open('output/nearest_neighbors.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Frame', 'Person_ID', 'Neighbor1_ID', 'Dist1', 'Neighbor2_ID', 'Dist2', 'Neighbor3_ID', 'Dist3'])
    writer.writerows(neighbor_log)

# Average proximity plot
plt.figure(figsize=(10, 4))
plt.plot(time_axis, avg_proximity_per_frame)
plt.xlabel('Frame Number')
plt.ylabel('Average Proximity (pixels)')
plt.title('Average Interpersonal Proximity Over Time')
plt.grid(True)
plt.savefig('output/avg_proximity_plot.png')
plt.close()
print(" Proximity plot saved at 'output/avg_proximity_plot.png'")

# NEW: Violations vs Time plot
plt.figure(figsize=(10, 4))
plt.plot(range(1, len(violations_per_frame) + 1), violations_per_frame, color='red')
plt.xlabel('Frame Number')
plt.ylabel('Violations Count')
plt.title('Violations Over Time')
plt.grid(True)
plt.savefig('output/violations_vs_time.png')
plt.close()
print(" Violations vs time plot saved at 'output/violations_vs_time.png'")

# NEW: End-of-run Risk Score
if total_people_detected > 0:
    risk_score = (total_violations_detected / total_people_detected) * 100
    if risk_score <= 20:
        risk_level = "Low"
    elif risk_score <= 50:
        risk_level = "Medium"
    else:
        risk_level = "High"
    print(f"Overall Crowd Risk: {risk_level} ({risk_score:.2f}%)")
else:
    print("No people detected — cannot calculate risk score.")

# Risk Zone Heatmap Generation (end-of-run)
print(" Starting risk zone heatmap generation...")
try:
    if all_centroids:
        heatmap_img = np.zeros((height, width), dtype=np.float32)
        for (x, y) in all_centroids:
            if 0 <= x < width and 0 <= y < height:
                heatmap_img[y, x] += 1
        heatmap_img = cv2.GaussianBlur(heatmap_img, (51, 51), 0)

        plt.figure(figsize=(10, 6))
        sns.heatmap(heatmap_img, cmap='hot', cbar=True)
        plt.title('Crowd Density Heatmap (Risk Zones)')
        plt.axis('off')
        plt.savefig('output/risk_zone_heatmap.png', bbox_inches='tight')
        plt.close()

        print(" Risk zone heatmap saved at 'output/risk_zone_heatmap.png'")
    else:
        print(" No centroids collected – heatmap not generated.")

except Exception as e:
    print(f" Exception during heatmap generation: {e}")

print(" Script completed.")