#  AI-Based Social Proximity Monitoring for Safer Public Space Design

This project implements a modular AI-powered system for monitoring social proximity in public spaces. The framework integrates YOLOv8 for accurate real-time person detection with DeepSORT for multi-object tracking, ensuring identity preservation across frames. The design emphasizes modularity, with detection, tracking, distance estimation, and visualization implemented as independent components, allowing flexibility and scalability for future extensions. Real-time feasibility is achieved through lightweight YOLOv8 variants, which maintain high accuracy while enabling deployment on GPU-enabled systems. The system is adaptable to both pre-recorded videos and live webcam streams, making it suitable for diverse scenarios such as malls, transport hubs, and large public events. Importantly, the design focuses on interpretability by producing outputs such as annotated videos, CSV logs, temporal violation plots, and spatial risk-zone heatmaps, thereby bridging the gap between raw video data and actionable insights for crowd management and safer urban space design.  

---

# Key Capabilities

- Real-time person detection using YOLOv8
- Multi-object tracking with persistent IDs using DeepSORT
- Proximity violation detection with configurable distance thresholds
- Interpretable outputs:
   - Annotated videos
   - CSV logs of nearest-neighbour distances
   - Temporal violation plots
   - Spatial risk-zone heatmaps

---

## System Overview
The pipeline follows a modular design
- Real-time **person detection** using Ultralytics YOLOv8.  
-  **DeepSORT tracking** with unique IDs for continuity across frames.  
-  **Violation detection** based on minimum distance thresholds.  
-  Export of **annotated video outputs** (bounding boxes, IDs, violation highlights).  
-  **CSV logs** for nearest-neighbour distances and violation events.  
-  **Plots & heatmaps** for temporal and spatial analysis.  

---

## Tech Stack

- Python
- Ultralytics YOLOv8
- DeepSORT
- OpenCV
- NumPy
- Matplotlib / Pandas (for analytics)


## 🛠️ How to Run

### 1. Setup    
```bash
pip install -r requirements.txt
```

### 5. Run the script
Place your test video (e.g., videos/sample.mp4) in the folder and run

```bash
python run.py
```

### Outputs

- Annotated video with bounding boxes (green = safe, red = violation).
- CSV log files of pairwise distances and violations.
- Plots showing average proximity and violations over time.
- Risk-zone heatmaps highlighting crowded areas.

### Limitations & Future Work

- Distance estimation is image-space based (camera calibration not applied)
- Future improvements:
  - Monocular depth estimation
  - Camera calibration for metric accuracy
  - Edge deployment (Jetson / OpenVINO)
  - Multi-camera fusion


## Why This Project Matters

This project demonstrates end-to-end ownership of a real-time computer vision system, covering model selection, system design, analytics, and interpretable outputs suitable for real-world decision-making.
