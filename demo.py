"""
Team Cramming - Obstacle Detection Demo (Vision-Based Autonomous 4WD Robot, Midterm)

Setup (once):   pip install ultralytics opencv-python
Put best.pt in the same folder as this file, then run:

  python demo.py                       live webcam (press q to quit)
  python demo.py --debug               ALSO shows weak detections in gray (to see what the model "sees")
  python demo.py --conf 0.20           lower threshold = fewer missed obstacles, more false alarms
  python demo.py --imgsz 640           try a larger inference size (can help with small/far objects)
  python demo.py --augment             test-time augmentation (slower, sometimes more sensitive)
  python demo.py --hold 10             remember obstacles for 10 frames (stops PATH CLEAR flicker)
  python demo.py --cam 1               use another camera index
  python demo.py --images my_folder    run on a folder of images (any key = next, q = quit)
  python demo.py --video clip.mp4      run on a video file
"""
import argparse
import glob
import os
import sys
import time
from collections import deque

import cv2
from ultralytics import YOLO

ORANGE, RED, GREEN = (0, 165, 255), (0, 0, 255), (0, 255, 0)  # BGR colours
BOX_COLOR, WEAK_COLOR = (255, 200, 0), (150, 150, 150)
TRAIN_SIZE = 416   # the model was trained at 416 x 416 with stretch-resize
WEAK_FLOOR = 0.10  # in --debug mode, weak detections down to this confidence are drawn in gray


def decide(boxes, frame_w):
    """boxes: list of (x1, y1, x2, y2) in frame pixels. Returns (message, colour).
    Priority: any obstacle in the CENTER third -> STOP. Otherwise the larger
    (closer-looking) obstacle on the left/right decides the steering."""
    if not boxes:
        return "PATH CLEAR -> MOVE FORWARD", GREEN
    left_limit, right_limit = frame_w / 3, 2 * frame_w / 3
    areas = {"L": 0, "C": 0, "R": 0}
    for x1, y1, x2, y2 in boxes:
        cx = (x1 + x2) / 2
        zone = "L" if cx < left_limit else ("R" if cx > right_limit else "C")
        areas[zone] = max(areas[zone], (x2 - x1) * (y2 - y1))
    if areas["C"] > 0:
        return "OBSTACLE CENTER -> STOP", RED
    if areas["L"] >= areas["R"]:
        return "OBSTACLE LEFT -> STEER RIGHT", ORANGE
    return "OBSTACLE RIGHT -> STEER LEFT", ORANGE


def draw_box(frame, box, label, color, text_color=(0, 0, 0)):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2)


def process(model, frame, opts, history=None):
    """Detect, draw boxes/labels/confidence, zone guides and the decision text.
    history: deque of recent frames' boxes (short-term memory) or None for single images."""
    h, w = frame.shape[:2]
    # Training images were stretch-resized to 416x416, so do the same here.
    small = cv2.resize(frame, (TRAIN_SIZE, TRAIN_SIZE))
    floor = min(opts.conf, WEAK_FLOOR) if opts.debug else opts.conf
    result = model.predict(small, conf=floor, imgsz=opts.imgsz, augment=opts.augment, verbose=False)[0]
    sx, sy = w / TRAIN_SIZE, h / TRAIN_SIZE

    boxes, seen = [], []
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        box = (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))
        conf = float(b.conf[0])
        name = model.names[int(b.cls[0])]
        label = f"{name} {conf:.2f}"
        if conf >= opts.conf:
            boxes.append(box)
            draw_box(frame, box, label, BOX_COLOR)
        elif opts.debug:                                   # weak detection: shown, NOT used for decisions
            draw_box(frame, box, "weak " + label, WEAK_COLOR, (255, 255, 255))
        seen.append(label)

    for x in (w // 3, 2 * w // 3):                         # zone guides: left | center | right
        cv2.line(frame, (x, 0), (x, h), (200, 200, 200), 1)

    # Short-term memory: an obstacle seen in the last few frames still counts,
    # so one missed frame does not flip the message to PATH CLEAR.
    if history is not None:
        history.append(boxes)
        decision_boxes = [bx for fr in history for bx in fr]
    else:
        decision_boxes = boxes
    msg, color = decide(decision_boxes, w)
    cv2.putText(frame, msg, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
    cv2.putText(frame, msg, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    if opts.debug:
        cv2.putText(frame, f"conf>={opts.conf}  imgsz={opts.imgsz}  detections: {', '.join(seen) or 'none'}",
                    (15, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame, msg


def open_capture(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened() and isinstance(source, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # fallback backend on Windows
    return cap


def run_stream(model, source, opts, title):
    cap = open_capture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open {'camera ' + str(source) if isinstance(source, int) else source}.")
        print("Close other apps using the camera, or try --cam 1. Fallback: --images <folder>.")
        return
    if isinstance(source, int):  # small camera frames = less CPU/RAM load on weak laptops
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("Running. Press 'q' in the video window to quit.")
    history = deque(maxlen=max(1, opts.hold))
    prev = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("End of stream or camera read failed.")
                break
            frame, _ = process(model, frame, opts, history)
            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (15, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow(title, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_images(model, folder, opts, title):
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*"))
                   if p.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    if not paths:
        print(f"[ERROR] No images found in '{folder}'.")
        return
    out_dir = "demo_images_output"
    os.makedirs(out_dir, exist_ok=True)
    for p in paths:
        frame = cv2.imread(p)
        if frame is None:
            print("[WARN] Cannot read", p)
            continue
        frame, msg = process(model, frame, opts, history=None)
        cv2.imwrite(os.path.join(out_dir, os.path.basename(p)), frame)
        print(f"{os.path.basename(p)} -> {msg}")
        cv2.imshow(title, frame)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
    print(f"Annotated images saved in '{out_dir}/'")


def main():
    ap = argparse.ArgumentParser(description="Obstacle detection demo")
    ap.add_argument("--weights", default="best.pt")
    ap.add_argument("--cam", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--images", help="folder of images instead of a camera")
    ap.add_argument("--video", help="video file instead of a camera")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default 0.25)")
    ap.add_argument("--imgsz", type=int, default=TRAIN_SIZE, help="inference size (default 416 = training size)")
    ap.add_argument("--augment", action="store_true", help="test-time augmentation (slower)")
    ap.add_argument("--hold", type=int, default=6, help="frames an obstacle is remembered (default 6)")
    ap.add_argument("--debug", action="store_true", help="also show weak detections in gray")
    opts = ap.parse_args()

    if not os.path.exists(opts.weights):
        print(f"[ERROR] '{opts.weights}' not found. Put best.pt next to demo.py.")
        return
    model = YOLO(opts.weights)
    title = "Team Cramming - Obstacle Avoidance Demo (q = quit)"

    if opts.images:
        run_images(model, opts.images, opts, title)
    elif opts.video:
        run_stream(model, opts.video, opts, title)
    else:
        run_stream(model, opts.cam, opts, title)


if __name__ == "__main__":
    main()
