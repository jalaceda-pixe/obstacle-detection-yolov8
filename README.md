# Vision-Based Obstacle Detection for an Autonomous 4WD Robot (Midterm)

A YOLOv8 Nano object detector that **sees and recognizes obstacles** from a camera and **simulates a steering decision** as text on the video feed. This is the vision part (Midterm) of a "Vision-Based Autonomous 4WD Robot" course project; motor control is reserved for the Final Project.

**Team Cramming** | BS CS 4B | Specialization: Obstacle Detection

## Demo behavior

The camera frame is split into three vertical zones (left, center, right). The center x-coordinate of each detected box decides the message:

| Situation | Overlay text | Color |
|---|---|---|
| Obstacle in the left third | `OBSTACLE LEFT -> STEER RIGHT` | Orange |
| Obstacle in the right third | `OBSTACLE RIGHT -> STEER LEFT` | Orange |
| Obstacle in the center third | `OBSTACLE CENTER -> STOP` (has priority) | Red |
| No obstacle | `PATH CLEAR -> MOVE FORWARD` | Green |

No motors are controlled at this stage; the output is text on the video only.

![Sample detections on test images](docs/figures/sample_detections.jpg)

## Methodology

1. **Dataset:** "Obstacle Detection" (v33) by *majorproject* on [Roboflow Universe](https://universe.roboflow.com/majorproject/obstacle-detection-g4wkd), licensed **CC BY 4.0**. The original dataset has 6 classes; the code keeps 5 (`Car`, `Cycle`, `Dog`, `Person`, `obstacle`) so that the project rule of 3 to 5 classes with at least 100 photos per class holds.
2. **Re-split by source photo:** the source dataset had no test set, and its validation set had almost no `Cycle` or `obstacle` images. The images were regrouped by source photo (so no photo, or augmented copy of it, appears in two sets) and split about 70% / 15% / 15% into train / validation / test, stratified by class (seed 42). Polygon labels were converted to bounding boxes.
3. **Model:** YOLOv8n (Ultralytics), pretrained on COCO and fine-tuned (transfer learning).
4. **Training:** 30 epochs, image size 416, batch 16, AdamW (auto-selected, lr 0.001111), `mixup=0.1`, seed 42, on a Colab Tesla T4 GPU (about 14 minutes).
5. **Evaluation:** best weights evaluated once on the held-out test set.
6. **Demo:** `demo.py` runs the model on a webcam, a folder of images, or a video, and overlays the simulated decision text. Frames are stretch-resized to 416x416 (same as the training images).

### Dataset summary

| Split | Images |
|---|---|
| Train (includes the dataset author's augmented copies) | 3,657 |
| Validation | 258 |
| Test | 258 |
| **Total** | **4,173** |

Original (non-augmented) photos per class: Car 251, Cycle 414, Dog 436, Person 515, obstacle 330.

![Dataset distribution](docs/figures/dataset_distribution.jpg)

## Results (test set: 258 images, 435 objects)

| Metric | Value |
|---|---|
| Precision | 0.873 |
| Recall | 0.749 |
| F1-score | 0.806 |
| mAP50 | 0.854 |
| mAP50-95 | 0.679 |

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Car | 0.843 | 0.683 | 0.822 | 0.615 |
| Cycle | 0.947 | 0.943 | 0.973 | 0.786 |
| Dog | 0.893 | 0.845 | 0.940 | 0.812 |
| Person | 0.851 | 0.618 | 0.816 | 0.570 |
| obstacle | 0.830 | 0.654 | 0.721 | 0.612 |

**Why mAP50 instead of accuracy?** Accuracy suits image classification. In object detection a model must decide what each object is, where it is, and how many there are, and there is no meaningful count of true negatives. mAP evaluates class correctness and box localization together, so it is the standard metric for detectors.

![Confusion matrix](docs/figures/confusion_matrix.jpg)

*The confusion matrix is computed at Ultralytics' default confidence of 0.001, so its background column is large.*

![Training curves](docs/figures/training_curves.jpg)

## Limitations

- The model recognizes only the 5 trained classes; other objects (for example a cat) may be assigned to the closest class such as `Person` or `Dog`.
- `obstacle` is the weakest class (its photos are visually varied, often large animals).
- The dataset is moderately imbalanced, and part of the validation/test images are augmented variants of source photos.
- Training images are web photographs, so performance on a robot camera or on photos shown on a screen can be lower.
- Informal live tests used bright lighting and short distances only.

## Project structure

```
.
├── demo.py                         # live webcam / image / video demo with decision overlay
├── notebooks/
│   └── Midterm_Demo_Explained.ipynb  # full pipeline (Colab) with explanations
├── models/
│   └── best.pt                     # trained YOLOv8n weights
├── docs/
│   └── figures/                    # result figures used in the report
├── requirements.txt
└── README.md
```

The dataset is not included (size and licensing). Download it from the Roboflow link above using Cell 2 of the notebook.

## How to run

**Live demo (laptop)**

```bash
pip install ultralytics opencv-python
python demo.py --weights models/best.pt                 # webcam, press q to quit
python demo.py --weights models/best.pt --images my_folder
python demo.py --weights models/best.pt --conf 0.25 --hold 10 --debug
```

Useful options: `--conf` (confidence threshold, default 0.25), `--hold` (frames an obstacle is remembered, stops flicker), `--debug` (also shows weak detections), `--imgsz`, `--augment`, `--cam`, `--video`.

**Reproduce training (Google Colab, GPU runtime)**

1. Open `notebooks/Midterm_Demo_Explained.ipynb` in Colab and set the runtime to a GPU.
2. In Cell 2, paste your own Roboflow API key (never commit a real key).
3. Run the cells in order: 1, 2, 2D, 3, 4, 6, 7, 8.

## Acknowledgements

- Dataset: *Obstacle Detection* by majorproject, Roboflow Universe, CC BY 4.0.
- Model and framework: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (Jocher, Chaurasia and Qiu, 2023); pretrained COCO weights.
- Libraries: PyTorch, OpenCV, NumPy, Matplotlib, Roboflow.

## Next steps (Final Project)

Integrate the detector with the 4WD chassis, motor driver and microcontroller; collect and label images from the robot's own camera; improve recall; and replace the text overlay with real motor commands.
