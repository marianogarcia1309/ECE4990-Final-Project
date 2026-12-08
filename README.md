# Thermal UAV Person Detection for SAR Missions

This repository contains the reproducible code for the project:

**Thermal UAV Person Detection Using YOLOv8 and DIoU Loss**

The project compares three Ultralytics YOLOv8 object detectors on thermal UAV imagery:

1. YOLOv8n with the standard CIoU box-regression loss
2. YOLOv8n with the DIoU box-regression loss
3. YOLOv8s with the standard CIoU box-regression loss

HIT-UAV is used for training and in-domain testing. AIResQ is held out as an independent external test set.

## Reported results

| Dataset | Model | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---|---:|---:|---:|---:|
| HIT-UAV | YOLOv8n CIoU | 0.895 | 0.856 | 0.908 | 0.488 |
| HIT-UAV | YOLOv8n DIoU | 0.887 | 0.859 | 0.908 | 0.481 |
| HIT-UAV | YOLOv8s CIoU | 0.892 | 0.870 | 0.920 | 0.497 |
| AIResQ | YOLOv8n CIoU | 0.232 | 0.189 | 0.164 | 0.066 |
| AIResQ | YOLOv8n DIoU | 0.260 | 0.272 | 0.205 | 0.085 |
| AIResQ | YOLOv8s CIoU | 0.353 | 0.275 | 0.255 | 0.103 |

## Repository structure

```text
.
├── configs/
│   ├── hit_uav_person.yaml
│   └── airesq_person.yaml
├── figures/
│   ├── training_curves.png
│   ├── hit_uav_comparison.png
│   └── airesq_comparison.png
├── notebooks/
│   └── colab_workflow.py
├── results/
│   └── summary.csv
├── src/
│   ├── prepare_person_dataset.py
│   ├── patch_diou.py
│   ├── train.py
│   ├── evaluate.py
│   └── plot_results.py
├── requirements.txt
└── README.md
```

## Installation

Use a GPU runtime when training:

```bash
git clone https://github.com/YOUR-USERNAME/thermal-uav-person-detection.git
cd thermal-uav-person-detection
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The experiments were run with Python 3.13, PyTorch with CUDA, and Ultralytics 8.4.230. A GPU is recommended; CPU training is possible but much slower.

## Dataset preparation

Do not upload the datasets to GitHub. Download them from their official sources and place them outside the repository. The preparation script expects an existing YOLO-format HIT-UAV directory with `images/` and `labels/` subdirectories:

```bash
python src/prepare_person_dataset.py \
  --source /path/to/yolo_hit_uav \
  --output /path/to/HIT-UAV-person
```

The script retains only class `0` (Person), rewrites retained labels to class `0`, copies images, and creates empty label files for background images. It writes a one-class dataset YAML file.

For AIResQ, organize the external benchmark in the same YOLO format and update `configs/airesq_person.yaml` with its absolute path. AIResQ is used only for testing.

## Training

Run each experiment in a fresh runtime or restore the original CIoU loss after the DIoU experiment:

```bash
# Baseline: YOLOv8n with CIoU
python src/train.py --model yolov8n.pt --loss ciou --name person_ciou_baseline \
  --data /path/to/HIT-UAV-person/hit_uav_person.yaml \
  --project /path/to/results/person_experiment

# Proposed comparison: YOLOv8n with DIoU
python src/train.py --model yolov8n.pt --loss diou --name person_diou_proposed \
  --data /path/to/HIT-UAV-person/hit_uav_person.yaml \
  --project /path/to/results/person_experiment

# Capacity baseline: YOLOv8s with CIoU
python src/train.py --model yolov8s.pt --loss ciou --name person_yolov8s_ciou_baseline \
  --data /path/to/HIT-UAV-person/hit_uav_person.yaml \
  --project /path/to/results/person_experiment
```

The training settings are 30 epochs, 640-pixel input, batch size 8, seed 42, and `device=0`. The DIoU implementation is version-sensitive because it modifies the installed Ultralytics loss file. The script checks for the expected CIoU line before editing; it will stop instead of silently changing an incompatible version.

## Evaluation

```bash
python src/evaluate.py \
  --weights /path/to/results/person_experiment/person_ciou_baseline/weights/best.pt \
  --data /path/to/HIT-UAV-person/hit_uav_person.yaml \
  --split test --name person_ciou_hit_test \
  --project /path/to/results/person_experiment

python src/evaluate.py \
  --weights /path/to/results/person_experiment/person_ciou_baseline/weights/best.pt \
  --data /path/to/AIResQ/airesq_person.yaml \
  --split test --name person_ciou_airesq_test \
  --project /path/to/results/person_experiment
```

Repeat evaluation for the DIoU and YOLOv8s weights. Ultralytics saves precision, recall, mAP, curves, and confusion matrices in each run directory.

## Regenerating figures

After training, place each run's `results.csv` in the expected run directories or pass a results root containing the three named runs:

```bash
python src/plot_results.py \
  --results-root /path/to/results/person_experiment \
  --output figures
```

## Important reproducibility notes

- The project is single-class person detection, not the original four-class HIT-UAV task.
- AIResQ is an external test set and must not be used for training or tuning.
- The reported numbers are from the archived final test outputs, not the last validation row in `results.csv`.
- Do not commit datasets, `best.pt` weights, Google Drive paths, API keys, or private files.
- Verify the final AIResQ citation details before submitting the paper.

## References

- Suo et al., “HIT-UAV: A High-Altitude Infrared Thermal Dataset for Unmanned Aerial Vehicle-Based Object Detection,” *Scientific Data*, 2023.
- Zheng et al., “Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression,” AAAI, 2020.
- Ultralytics YOLOv8 implementation: https://github.com/ultralytics/ultralytics
