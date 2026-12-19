"""
Team Cramming - Vision-Based Obstacle Avoidance Robot (Final Project)

ONE script: camera -> YOLOv8 model -> decision -> text overlay -> motor command to the Arduino.

Setup:   pip install ultralytics opencv-python pyserial
Files:   best.pt (or an exported folder such as best_ncnn_model) next to this file.

  python demo.py                                   laptop test: webcam + overlay, no motors
  python demo.py --images my_folder                test on a folder of images
  python demo.py --video clip.mp4                  test on a video
  python demo.py --debug                           also show weak detections (gray) and the "near" line
  python demo.py --weights best_ncnn_model --imgsz 320 --serial /dev/ttyUSB0 --headless
                                                   ON THE ROBOT: Pi sends commands to the Arduino
  Windows serial port example:  --serial COM3
  Phone-as-relay example:       --serial socket://192.168.137.5:2323   (the phone's USB-serial-to-TCP bridge app address)

Commands sent to the Arduino (one letter each frame):  F forward  L left  R right  B reverse  S stop
Press q in the video window (or Ctrl+C when --headless) to quit. The robot is always told to STOP on exit.
"""
import os

# keep memory use low on small computers (must be set before numpy/cv2 load)
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import glob
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
from ultralytics import YOLO

try:
    import serial  # pyserial, only needed with --serial
except ImportError:
    serial = None

# ====================== DECISION SETTINGS (tune during testing) ======================
NEAR_Y = 0.55          # a box counts as "near" if its bottom edge is below this fraction of frame height
ZONE_BLOCKED = 0.25    # a zone is blocked if obstacles cover at least this fraction of its width
BIG_AREA = 0.35        # one box covering this fraction of the frame = too big / too close -> reverse
BIG_WIDTH = 0.80       # one box this wide (fraction of frame width) = too big / too close -> reverse
WEAK_FLOOR = 0.10      # --debug draws weak detections down to this confidence
STALE_S = 0.7          # no fresh video frame for this long -> send STOP
TURN_COMMIT_FRAMES = 4 # keep turning this many frames after the obstacle leaves the view
# =====================================================================================

ORANGE, RED, GREEN = (0, 165, 255), (0, 0, 255), (0, 255, 0)  # BGR colors
BOX_COLOR, WEAK_COLOR = (255, 200, 0), (150, 150, 150)


@dataclass
class Decision:
    command: str    # F, L, R, B or S
    message: str
    color: tuple
    coverage: dict


def _coverage(boxes, z0, z1):
    """Fraction of the zone [z0, z1] covered horizontally by the boxes."""
    spans = sorted((max(b[0], z0), min(b[2], z1)) for b in boxes if b[2] > z0 and b[0] < z1)
    covered, cur_end = 0.0, z0
    for s, e in spans:
        s = max(s, cur_end)
        if e > s:
            covered += e - s
            cur_end = e
    return covered / (z1 - z0)


def decide(boxes, frame_w, frame_h):
    """boxes: list of (x1, y1, x2, y2) in pixels. Returns a Decision.
    - nothing near            -> F
    - obstacle too big/close  -> B (reverse)
    - obstacle in the center  -> turn toward a free side; both sides blocked -> B
    - obstacle on one side    -> steer away from it
    - both sides blocked, center free -> F (drive through the gap)"""
    near = [b for b in boxes if b[3] >= NEAR_Y * frame_h]
    third = frame_w / 3.0
    cov = {"L": _coverage(near, 0, third),
           "C": _coverage(near, third, 2 * third),
           "R": _coverage(near, 2 * third, frame_w)}

    if not near:
        return Decision("F", "PATH CLEAR -> MOVE FORWARD", GREEN, cov)

    for x1, y1, x2, y2 in near:
        if ((x2 - x1) * (y2 - y1)) / float(frame_w * frame_h) >= BIG_AREA or (x2 - x1) / float(frame_w) >= BIG_WIDTH:
            return Decision("B", "OBSTACLE TOO BIG / CLOSE -> REVERSE", RED, cov)

    left_free, center_free, right_free = (cov["L"] < ZONE_BLOCKED, cov["C"] < ZONE_BLOCKED, cov["R"] < ZONE_BLOCKED)

    if not center_free:
        if left_free and right_free:
            if cov["L"] < cov["R"]:
                return Decision("L", "OBSTACLE CENTER -> TURN LEFT", ORANGE, cov)
            return Decision("R", "OBSTACLE CENTER -> TURN RIGHT", ORANGE, cov)
        if left_free:
            return Decision("L", "OBSTACLE CENTER -> TURN LEFT", ORANGE, cov)
        if right_free:
            return Decision("R", "OBSTACLE CENTER -> TURN RIGHT", ORANGE, cov)
        return Decision("B", "ALL BLOCKED -> REVERSE", RED, cov)

    if not left_free and right_free:
        return Decision("R", "OBSTACLE LEFT -> STEER RIGHT", ORANGE, cov)
    if not right_free and left_free:
        return Decision("L", "OBSTACLE RIGHT -> STEER LEFT", ORANGE, cov)
    if not left_free and not right_free:
        return Decision("F", "GAP AHEAD -> MOVE FORWARD", GREEN, cov)
    return Decision("F", "PATH CLEAR -> MOVE FORWARD", GREEN, cov)


class MotorLink:
    """Sends one-letter commands to the Arduino over USB serial."""

    def __init__(self, port, baud=9600):
        if serial is None:
            raise RuntimeError("pyserial is not installed. Run: pip install pyserial")
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0)   # COM3, /dev/ttyUSB0 or socket://PHONE_IP:PORT
        time.sleep(2.0)  # the Arduino resets when the port opens
        print(f"Motor link open on {port}")

    def send(self, cmd):
        self.ser.write(cmd.encode())

    def close(self):
        try:
            self.ser.write(b"S")   # always stop on exit
            time.sleep(0.1)
            self.ser.close()
        except Exception:
            pass


def draw_box(frame, box, label, color, text_color=(0, 0, 0)):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2)


def process(model, frame, opts, history=None):
    """Detect, draw boxes/labels/confidence, zone guides and decision text. Returns (frame, Decision)."""
    h, w = frame.shape[:2]
    s = opts.imgsz
    small = cv2.resize(frame, (s, s))              # stretch-resize, same as the training preprocessing
    floor = min(opts.conf, WEAK_FLOOR) if opts.debug else opts.conf
    result = model.predict(small, conf=floor, imgsz=s, verbose=False)[0]
    sx, sy = w / s, h / s

    boxes, seen = [], []
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        box = (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))
        conf = float(b.conf[0])
        label = f"{model.names[int(b.cls[0])]} {conf:.2f}"
        if conf >= opts.conf:
            boxes.append(box)
            draw_box(frame, box, label, BOX_COLOR)
        elif opts.debug:
            draw_box(frame, box, "weak " + label, WEAK_COLOR, (255, 255, 255))
        seen.append(label)

    for x in (w // 3, 2 * w // 3):                  # zone guides: left | center | right
        cv2.line(frame, (x, 0), (x, h), (200, 200, 200), 1)
    if opts.debug:                                  # boxes must reach below this line to count as "near"
        cv2.line(frame, (0, int(NEAR_Y * h)), (w, int(NEAR_Y * h)), (255, 0, 255), 1)

    if history is not None:                         # short memory so one missed frame does not flip the decision
        history.append(boxes)
        decision_boxes = [bx for fr in history for bx in fr]
    else:
        decision_boxes = boxes
    d = decide(decision_boxes, w, h)

    cv2.putText(frame, d.message, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
    cv2.putText(frame, d.message, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, d.color, 2)
    cv2.putText(frame, f"CMD: {d.command}", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if opts.debug:
        cv2.putText(frame, f"conf>={opts.conf} imgsz={s} cov L/C/R="
                           f"{d.coverage['L']:.2f}/{d.coverage['C']:.2f}/{d.coverage['R']:.2f}  {', '.join(seen) or 'none'}",
                    (15, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return frame, d


def open_capture(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened() and isinstance(source, int) and sys.platform.startswith("win"):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    return cap


class FrameGrabber:
    """Reads the camera in a background thread and keeps only the NEWEST frame,
    so decisions are never made on old buffered video (this removes most of the lag)."""

    def __init__(self, cap):
        self.cap, self.frame, self.stamp, self.alive = cap, None, 0.0, True
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.stamp = f, time.time()
            else:
                time.sleep(0.02)

    def latest(self):
        with self.lock:
            return self.frame, self.stamp

    def stop(self):
        self.alive = False


def run_stream(model, source, opts, title, link=None):
    cap = open_capture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open {'camera ' + str(source) if isinstance(source, int) else source}.")
        if link:
            link.send("S")
        return
    live = isinstance(source, int) or str(source).lower().startswith(("http", "rtsp"))
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)      # small frames = less load on weak computers
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    grab = FrameGrabber(cap) if live else None
    print("Running. " + ("Press Ctrl+C to quit." if opts.headless else "Press 'q' in the video window to quit."))
    history = deque(maxlen=max(1, opts.hold))
    prev, last_cmd, frames, last_stamp = time.time(), None, 0, 0.0
    turn_cmd, turn_left = "F", 0
    try:
        while True:
            if grab:
                frame, stamp = grab.latest()
                if frame is None or time.time() - stamp > STALE_S:   # no fresh video -> stop the robot
                    if link:
                        link.send("S")
                    if last_cmd != "NOVIDEO":
                        print("NO FRESH VIDEO -> STOP")
                        last_cmd = "NOVIDEO"
                    if opts.headless:
                        time.sleep(0.03)
                    elif cv2.waitKey(30) & 0xFF == ord("q"):
                        break
                    continue
                if stamp == last_stamp:                              # no new frame yet
                    time.sleep(0.005)
                    continue
                last_stamp = stamp
                frame = frame.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed or stream ended -> STOP.")
                    break
            frame, d = process(model, frame, opts, history)
            cmd = d.command
            if cmd in ("L", "R"):                                    # keep turning a few frames after the obstacle leaves the view
                turn_cmd, turn_left = cmd, TURN_COMMIT_FRAMES
            elif cmd == "F" and turn_left > 0:
                cmd, turn_left = turn_cmd, turn_left - 1
            else:
                turn_left = 0
            if link:
                link.send(cmd)                      # sent every frame; the Arduino stops if commands stop arriving
            if cmd != last_cmd:
                print(f"{cmd}  {d.message}")
                last_cmd = cmd
            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            frames += 1
            if opts.headless and frames % 20 == 0:
                print(f"FPS: {fps:.1f}")
            if not opts.headless:
                cv2.putText(frame, f"FPS: {fps:.1f}  SENT: {cmd}", (15, frame.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.imshow(title, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        if grab:
            grab.stop()
        if link:
            link.close()                            # sends STOP
        cap.release()
        if not opts.headless:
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
        frame, d = process(model, frame, opts, history=None)
        cv2.imwrite(os.path.join(out_dir, os.path.basename(p)), frame)
        print(f"{os.path.basename(p)} -> {d.command}  {d.message}")
        if not opts.headless:
            cv2.imshow(title, frame)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break
    if not opts.headless:
        cv2.destroyAllWindows()
    print(f"Annotated images saved in '{out_dir}/'")


def main():
    ap = argparse.ArgumentParser(description="Obstacle avoidance robot: vision + decision + motor commands")
    ap.add_argument("--weights", default="best.pt", help="best.pt or an exported folder (e.g. best_ncnn_model)")
    ap.add_argument("--imgsz", type=int, default=416, help="model input size (416 for best.pt; match the export size, e.g. 320)")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence threshold (default 0.25)")
    ap.add_argument("--hold", type=int, default=3, help="frames an obstacle is remembered (default 3; keep small on a slow Pi)")
    ap.add_argument("--cam", default="0", help="camera index (0) or a phone/IP camera URL, e.g. http://192.168.137.5:8080/video")
    ap.add_argument("--images", help="folder of images instead of a camera (never drives motors)")
    ap.add_argument("--video", help="video file instead of a camera (never drives motors)")
    ap.add_argument("--serial", help="Arduino serial port, e.g. /dev/ttyUSB0 or COM3 (enables motor commands)")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--headless", action="store_true", help="no video window (for the robot, run from the terminal)")
    ap.add_argument("--debug", action="store_true", help="show weak detections and decision details")
    opts = ap.parse_args()

    if not os.path.exists(opts.weights):
        print(f"[ERROR] '{opts.weights}' not found. Put it next to demo.py or pass --weights.")
        return
    model = YOLO(opts.weights)
    title = "Team Cramming - Obstacle Avoidance Robot (q = quit)"

    if opts.images:
        run_images(model, opts.images, opts, title)
    elif opts.video:
        run_stream(model, opts.video, opts, title, link=None)
    else:
        link = MotorLink(opts.serial, opts.baud) if opts.serial else None
        cam = int(opts.cam) if str(opts.cam).isdigit() else opts.cam
        run_stream(model, cam, opts, title, link)


if __name__ == "__main__":
    main()
