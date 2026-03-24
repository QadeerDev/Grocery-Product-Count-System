import cv2
import torch
import numpy as np
import random
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

# ═══════════════════════════════════════════════
# CONFIG — only edit this block
# ═══════════════════════════════════════════════
WEIGHTS_PATH = "best.pt"
VIDEO_PATH   = "i2.mp4"
OUTPUT_PATH  = "grocery_output.mp4"

CONF_THRESH  = 0.40

# 🔥 SPECIAL CLASS (FANTA)
SPECIAL_CLASS_ID = 3      # Fanta 500ml
SPECIAL_CONF     = 0.95   # 95% threshold

SKIP_FRAMES  = 1
IMG_SIZE     = (640, 640)
SHOW_PREVIEW = True
PREVIEW_SPEED = 0.35
OUTPUT_SPEED  = 0.50
# ═══════════════════════════════════════════════


# ── Load model ──────────────────────────────────
print("⏳ Loading model...")
model  = YOLO(WEIGHTS_PATH)
names  = model.names
nc     = len(names)
device = 0 if torch.cuda.is_available() else "cpu"
print(f"✅ Model loaded | {nc} classes | {'GPU' if device==0 else 'CPU'}")

random.seed(42)
COLORS = {
    i: tuple(random.randint(60, 220) for _ in range(3))
    for i in range(nc)
}


# ═══════════════════════════════════════════════
# DRAW — Bounding Boxes
# ═══════════════════════════════════════════════
def draw_boxes(frame, results):
    counts = Counter()

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])

        # 🔥 FANTA FILTER (IMPORTANT)
        if cls_id == SPECIAL_CLASS_ID and conf < SPECIAL_CONF:
            continue

        x1,y1,x2,y2 = map(int, box.xyxy[0])
        color        = COLORS[cls_id]
        counts[cls_id] += 1

        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

        label = f"{names[cls_id]} {conf:.2f}"
        (lw,lh), bl = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)

        cv2.rectangle(frame,
                      (x1, y1 - lh - bl - 5),
                      (x1 + lw + 5, y1), color, -1)

        cv2.putText(frame, label,
                    (x1 + 3, y1 - bl - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (255,255,255), 1, cv2.LINE_AA)

    return frame, counts


# ═══════════════════════════════════════════════
# DRAW — Count HUD Panel
# ═══════════════════════════════════════════════
def draw_hud(frame, class_counts, fps_val):
    h, w = frame.shape[:2]
    if not class_counts:
        return frame

    sorted_counts = sorted(class_counts.items(), key=lambda x: -x[1])
    top_n         = sorted_counts[:15]
    total_items   = sum(class_counts.values())

    pad     = 10
    line_h  = 22
    bar_max = 100
    panel_w = 305
    panel_h = pad + 30 + len(top_n) * line_h + 34 + pad

    roi  = frame[0:panel_h, 0:panel_w]
    dark = np.zeros_like(roi)
    frame[0:panel_h, 0:panel_w] = cv2.addWeighted(
        roi, 0.28, dark, 0.72, 0)

    cv2.putText(frame, "GROCERY COUNTER",
                (pad, 22), cv2.FONT_HERSHEY_DUPLEX,
                0.62, (0, 215, 255), 1, cv2.LINE_AA)

    cv2.line(frame, (pad, 29),
             (panel_w - pad, 29), (0, 215, 255), 1)

    max_count = top_n[0][1] if top_n else 1

    for i, (cls_id, count) in enumerate(top_n):
        y      = 29 + pad + i * line_h
        color  = COLORS[cls_id]
        bar_w  = max(int((count / max_count) * bar_max), 5)

        cv2.rectangle(frame,
                      (pad, y + 3),
                      (pad + bar_w, y + 15),
                      color, -1)

        txt = f"{names[cls_id][:16]:<16} x{count}"

        cv2.putText(frame, txt,
                    (pad + bar_max + 8, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.41,
                    (235,235,235), 1, cv2.LINE_AA)

    div_y    = 29 + pad + len(top_n) * line_h + 4
    footer_y = div_y + 20

    cv2.line(frame, (pad, div_y),
             (panel_w - pad, div_y), (60,60,60), 1)

    cv2.putText(frame,
                f"TOTAL: {total_items}   {fps_val:.1f} FPS",
                (pad, footer_y),
                cv2.FONT_HERSHEY_DUPLEX, 0.52,
                (50,255,140), 1, cv2.LINE_AA)

    return frame


# ═══════════════════════════════════════════════
# MAIN INFERENCE LOOP
# ═══════════════════════════════════════════════
def run_inference(video_path, output_path, conf, skip_frames, img_size,
                  show_preview=True, preview_speed=1.0, output_speed=1.0):

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open: {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_fps     = cap.get(cv2.CAP_PROP_FPS)
    safe_fps     = orig_fps if orig_fps and orig_fps > 0 else 30.0

    out_fps = max((safe_fps / max(skip_frames, 1)) * max(output_speed, 0.05), 1.0)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_path, fourcc, out_fps, img_size)

    import time
    frame_idx = 0
    overall   = Counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % skip_frames != 0:
            frame_idx += 1
            continue

        frame = cv2.resize(frame, img_size)

        t0 = time.time()

        results = model.predict(
            frame, conf=conf, verbose=False, device=device
        )[0]

        fps_val = 1 / (time.time() - t0 + 1e-6)

        frame, counts = draw_boxes(frame, results)
        overall      += counts
        frame         = draw_hud(frame, counts, fps_val)

        out.write(frame)

        if show_preview:
            cv2.imshow("Preview", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print("\n✅ DONE")


# ═══════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    run_inference(
        video_path  = VIDEO_PATH,
        output_path = OUTPUT_PATH,
        conf        = CONF_THRESH,
        skip_frames = SKIP_FRAMES,
        img_size    = IMG_SIZE,
        show_preview= SHOW_PREVIEW,
        preview_speed= PREVIEW_SPEED,
        output_speed = OUTPUT_SPEED,
    )