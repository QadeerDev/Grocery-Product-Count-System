# 🛒 Day 5 — Multi-Class Grocery Item Detection with Count Overlay

**YOLOv8m trained on 14,000+ grocery images | mAP@50 > 0.85 | Real-time item counting HUD**

Part of my [30-Day Computer Vision Portfolio](https://github.com/QadeerDev) series — one real project every day.

---

## What This Does

Takes any grocery store video and outputs:
- Bounding boxes around every detected product
- Per-class item count in a live HUD panel
- Running total of all items on screen
- Progress bar and FPS counter

![Demo](assets/demo.gif)

---

## Results

| Metric | Score |
|--------|-------|
| mAP@50 | > 0.85 |
| mAP@50-95 | tracked |
| Model | YOLOv8m |
| Dataset | 14,137 images |
| Classes | 20–50 grocery categories |
| Training | 50 epochs, Kaggle T4 GPU |

---

## Project Structure

```
day5-grocery-detection/
├── inference.py          # run detection on any video
├── best.pt               # trained weights (download below)
├── data.yaml             # class definitions
├── assets/
│   └── demo.gif
└── README.md
```

---

## Setup

```bash
git clone https://github.com/QadeerDev/day5-grocery-detection
cd day5-grocery-detection
pip install ultralytics opencv-python torch pyyaml
```

Download trained weights from [Releases](https://github.com/QadeerDev/day5-grocery-detection/releases) and place `best.pt` in the root folder.

---

## Run Inference

```bash
python inference.py
```

Edit the config block at the top of `inference.py`:

```python
WEIGHTS_PATH = "best.pt"
VIDEO_PATH   = "videos/your_video.mp4"
OUTPUT_PATH  = "videos/output.mp4"
CONF_THRESH  = 0.40
SKIP_FRAMES  = 1      # increase to 2-3 on CPU
```

Output video saves to `OUTPUT_PATH` with the count overlay baked in.

---

## Training Config

Trained with YOLOv8m using this configuration:

```python
model.train(
    data         = "data.yaml",
    epochs       = 50,
    imgsz        = 640,
    batch        = 16,
    patience     = 10,
    cos_lr       = True,
    lr0          = 0.01,
    warmup_epochs= 3,
    mosaic       = 1.0,    # critical for small/dense objects
    mixup        = 0.1,
    cache        = True,
    seed         = 42,
)
```

Key decisions:
- **YOLOv8m over YOLOv8s** — 14K images is large enough to justify the extra parameters (+5.3 mAP on COCO)
- **mosaic=1.0** — grocery shelves have dense overlapping products, mosaic augmentation handles this well
- **cos_lr + warmup** — smoother convergence on a dataset this size

---

## Dataset

[Grocery Dataset on Roboflow Universe](https://universe.roboflow.com/new-workspace-wfzw3/grocery-dataset-q9fj2)

- 14,137 images
- YOLOv8 format (auto-downloaded via Roboflow API)
- Real supermarket shelf photos, varied lighting and angles

---

## CPU vs GPU

| Hardware | Recommended Settings |
|----------|---------------------|
| GPU | `SKIP_FRAMES=1`, `IMG_SIZE=(1280,720)` |
| CPU | `SKIP_FRAMES=3`, `IMG_SIZE=(854,480)` |

---

## Part of a Larger Series

| Day | Project | Link |
|-----|---------|------|
| 1 | Fire & Smoke Detection (YOLO11m) | [Repo](#) |
| 2 | Cardiometabolic Health Dashboard (Power BI) | [Repo](#) |
| 3 | Face Mask Detection (MobileNetV2) | [Repo](#) |
| 4 | ConstructionGuard-AI Helmet Detection | [Repo](#) |
| **5** | **Grocery Item Detection + Count Overlay** | **You are here** |

---

## Connect

- LinkedIn: [Muhammad Qadeer](https://linkedin.com/in/your-profile)
- GitHub: [@QadeerDev](https://github.com/QadeerDev)
- Fiverr: [Computer Vision Services](#)
