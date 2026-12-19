# Vision-Based Obstacle Detection for an Autonomous 4WD Robot (Final Project)

An autonomous 4WD robot obstacle detection system powered by a **YOLOv8 Nano** object detector and an **Arduino Uno + L298N** motor driver. It detects household obstacles in real time from a camera feed, determines the steering zone, and drives the robot's motors.

**Team Cramming** | BS CS 4B | Specialization: Obstacle Detection

## System Behavior & Demo

The camera frame is split into three vertical zones (left, center, right). The center x-coordinate of each detected bounding box determines the steering decision:

| Situation | Decision | Overlay Color |
|---|---|---|
| Obstacle in the left third | `OBSTACLE LEFT -> STEER RIGHT` | Orange |
| Obstacle in the right third | `OBSTACLE RIGHT -> STEER LEFT` | Orange |
| Obstacle in the center third | `OBSTACLE CENTER -> STOP` (has priority) | Red |
| No obstacle | `PATH CLEAR -> MOVE FORWARD` | Green |

### Hardware & Testing Documentation

* **Demo Video 1:**

 [ https://github.com/user-attachments/assets/PASTE-ID-1](https://github.com/user-attachments/assets/55782a43-497b-46ff-aff0-38484ae813af)

* **Demo Video 2:**

  [https://github.com/user-attachments/assets/PASTE-ID-2](https://github.com/user-attachments/assets/9db8a4e8-c45b-45ed-bf07-e95be6d5f2c5)

*(Tip: To make these videos play directly inside the README instead of linking to the file page, drag and drop the `.mp4` files into a GitHub Issue comment and paste the generated `user-attachments` links here.)*

#### Arduino Uno & L298N Motor Driver Wiring

| Overview | Pin Layout |
|---|---|
| ![Arduino and L298N wiring 1](docs/documentation/arduino-l298n-wiring-01.jpg) | ![Arduino and L298N wiring 2](docs/documentation/arduino-l298n-wiring-02.jpg) |
| ![Arduino and L298N wiring 3](docs/documentation/arduino-l298n-wiring-03.jpg) | ![Arduino and L298N wiring 4](docs/documentation/arduino-l298n-wiring-04.jpg) |

## Methodology

1. **Dataset:** Merged household object detection dataset (`household-object-detection/dataset/1`) filtered to 5 target classes: `Chair`, `Table`, `Box`, `Backpack`, and `Book`. Images without target labels were skipped (6,174 removed), keeping every class above 150 original images (`Chair` 358, `Table` 412, `Box` 201, `Backpack` 531, `Book` 798).
2. **Data Splitting:** Re-split into train / validation / test sets to prevent data leakage: 1,962 train, 329 validation, and 329 test images.
3. **Model:** YOLOv8n (`yolov8n.pt`, Ultralytics) fine-tuned via transfer learning (3,133,679 fused parameters, 8.6 GFLOPs).
4. **Training:** 40 epochs, image size 416, batch size 16, `AdamW(lr=0.001111, momentum=0.9)` on a Google Colab Tesla T4 GPU (~13.3 minutes / 0.221 hours). Mosaic closed at epoch 31.
5. **Hardware Control:** `robot_motors.ino` drives the 4WD chassis through an **Arduino Uno** and **L298N** dual H-bridge motor driver, paired with `demo.py` for live detection and zone-based steering logic.

### Dataset Distribution (Final Run)

![Dataset distribution (Finals)](docs/figures/dataset-distribution-finals.png)

## Results (Final Validation Set: 329 images, 524 instances)

| Class / Scope | Val Images | Instances | Precision | Recall | mAP50 | mAP50-95 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **All** | 329 | 524 | 0.890 | 0.667 | 0.781 | 0.618 |
| **Chair** | 53 | 68 | 0.915 | 0.618 | 0.747 | 0.657 |
| **Table** | 62 | 69 | 0.919 | 0.609 | 0.792 | 0.602 |
| **Box** | 30 | 55 | 0.932 | 0.782 | 0.872 | 0.674 |
| **Backpack** | 80 | 92 | 0.904 | 0.837 | 0.892 | 0.711 |
| **Book** | 123 | 240 | 0.783 | 0.487 | 0.602 | 0.444 |

* **Inference Speed (Tesla T4):** 0.3 ms preprocess, 1.7 ms inference, 1.4 ms postprocess per image.

![Training results (Finals)](docs/figures/training-result-finals.png)

**Why mAP50 instead of accuracy?** Accuracy suits image classification. In object detection a model must decide what each object is, where it is, and how many there are, and there is no meaningful count of true negatives. mAP evaluates class correctness and box localization together, so it is the standard metric for detectors.

## Previous Stage (Midterm Reference)

The midterm figures, notebook, and baseline detector (`Car`, `Cycle`, `Dog`, `Person`, `obstacle`) remain archived inside the repository for comparison:
* Notebook: `notebooks/Midterm_Demo_Explained.ipynb`
* Figures: `docs/figures/sample_detections.jpg`, `docs/figures/dataset_distribution.jpg`, `docs/figures/confusion_matrix.jpg`, `docs/figures/training_curves.jpg`

## Limitations

- `Book` has the lowest recall (0.487) because small or clustered books are harder to detect at `imgsz=416`.
- Training class imbalance (`Backpack`: 772 images vs. `Box`: 152 images) can affect confidence calibration.
- Validation and training loss curves were still decreasing at epoch 40, indicating room for improvement with additional epochs.
- The model only detects the 5 trained household classes; unseen obstacle types may be missed or misclassified.

## Project Structure

```text
.
├── demo.py                             # live camera / image / video detection & steering logic
├── robot_motors.ino                    # Arduino Uno + L298N motor control sketch
├── requirements.txt                    # Python dependencies
├── README.md
├── models/
│   └── best.pt                         # final trained YOLOv8n weights
├── notebooks/
│   ├── Final_Training_Notebook.ipynb   # final training pipeline (Google Colab)
│   └── Midterm_Demo_Explained.ipynb    # midterm training pipeline (Google Colab)
└── docs/
    ├── documentation/
    │   ├── arduino-l298n-wiring-01.jpg
    │   ├── arduino-l298n-wiring-02.jpg
    │   ├── arduino-l298n-wiring-03.jpg
    │   ├── arduino-l298n-wiring-04.jpg
    │   ├── demo-video-1.mp4
    │   └── demo-video-2.mp4
    └── figures/
        ├── dataset-distribution-finals.png
        ├── training-result-finals.png
        ├── confusion_matrix.jpg        # midterm archive
        ├── dataset_distribution.jpg    # midterm archive
        ├── sample_detections.jpg       # midterm archive
        └── training_curves.jpg         # midterm archive
