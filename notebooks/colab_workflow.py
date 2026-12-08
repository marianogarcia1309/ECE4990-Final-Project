"""Colab-friendly command reference for the project.

Paste the cells into a notebook in order, changing the paths for your own
Google Drive and downloaded datasets. The actual reusable implementation is in
src/; this file is intentionally short so it is easy to follow in Colab.
"""

# Cell 1: install packages
# !pip install -q ultralytics==8.4.230 pyyaml pandas matplotlib

# Cell 2: check GPU
import torch

print("GPU available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
assert torch.cuda.is_available(), "Connect a GPU runtime before training."

# Cell 3: prepare the person-only HIT-UAV dataset
# !python src/prepare_person_dataset.py \
#   --source /content/HIT-UAV-Infrared-Thermal-Dataset/yolo_hit_uav \
#   --output /content/HIT-UAV-person

# Cell 4: train the baseline
# !python src/train.py --model yolov8n.pt --loss ciou \
#   --data /content/HIT-UAV-person/hit_uav_person.yaml \
#   --project /content/drive/MyDrive/4990_CV_results/person_experiment \
#   --name person_ciou_baseline

# Cell 5: train the DIoU model
# !python src/train.py --model yolov8n.pt --loss diou \
#   --data /content/HIT-UAV-person/hit_uav_person.yaml \
#   --project /content/drive/MyDrive/4990_CV_results/person_experiment \
#   --name person_diou_proposed

# Cell 6: restore CIoU before training the next model if the same runtime is used
# !python src/patch_diou.py restore

# Cell 7: train the larger capacity baseline
# !python src/train.py --model yolov8s.pt --loss ciou \
#   --data /content/HIT-UAV-person/hit_uav_person.yaml \
#   --project /content/drive/MyDrive/4990_CV_results/person_experiment \
#   --name person_yolov8s_ciou_baseline

# Cell 8: evaluate each model on HIT-UAV and AIResQ
# !python src/evaluate.py --weights WEIGHTS --data hit_uav_person.yaml \
#   --split test --project PROJECT --name MODEL_hit_test
# !python src/evaluate.py --weights WEIGHTS --data airesq_person.yaml \
#   --split test --project PROJECT --name MODEL_airesq_test
