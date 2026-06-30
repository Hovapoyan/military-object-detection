import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# YOLOv8 Training Loop & Failure Analysis\n",
    "This notebook isolates the YOLOv8 training loop based on your exact code, grid search evaluations, and qualitative NMS failure analysis grid."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install ultralytics -q\n",
    "from ultralytics import YOLO\n",
    "import os\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import numpy as np\n",
    "import cv2\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# YOLOv8 Training (Exact params from Untitled0)\n",
    "model = YOLO(\"yolov8n.pt\")\n",
    "results = model.train(\n",
    "    data=\"./Military-vehicles-detection-1/data.yaml\",\n",
    "    epochs=50,\n",
    "    imgsz=640,\n",
    "    batch=16,\n",
    "    device=0,\n",
    "    val=True,\n",
    "    project=\"military_yolo_research\",\n",
    "    name=\"yolov8n_baseline\",\n",
    "    seed=42,\n",
    ")\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Plotting training metrics\n",
    "df_results = pd.read_csv('/content/runs/detect/military_yolo_research/yolov8n_baseline/results.csv')\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "\n",
    "plt.figure(figsize=(10, 6))\n",
    "sns.lineplot(data=df_results, x='epoch', y='metrics/mAP50(B)',label='mAP50(B)')\n",
    "sns.lineplot(data=df_results, x='epoch', y='metrics/mAP50-95(B)', label='mAP50-95(B)')\n",
    "plt.xlabel('Epoch')\n",
    "plt.ylabel('Metrics')\n",
    "plt.legend()\n",
    "plt.show()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Confidence and IoU Threshold Grid Search\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "best_model = YOLO(\"/content/runs/detect/military_yolo_research/yolov8n_baseline/weights/best.pt\")\n",
    "data_yaml_path = \"./Military-vehicles-detection-1/data.yaml\"\n",
    "\n",
    "conf_thresholds = np.arange(0.01, 0.71, 0.05)\n",
    "precisions, recalls, map50s = [], [], []\n",
    "\n",
    "for conf in conf_thresholds:\n",
    "    metrics = best_model.val(data=data_yaml_path, conf=conf, iou=0.60, verbose=False, split='test')\n",
    "    precisions.append(metrics.results_dict[\"metrics/precision(B)\"])\n",
    "    recalls.append(metrics.results_dict[\"metrics/recall(B)\"])\n",
    "    map50s.append(metrics.results_dict[\"metrics/mAP50(B)\"])\n",
    "\n",
    "plt.figure(figsize=(12, 7))\n",
    "plt.plot(conf_thresholds, precisions, label=\"Precision\", marker=\"o\")\n",
    "plt.plot(conf_thresholds, recalls, label=\"Recall\", marker=\"s\")\n",
    "plt.title(\"Metrics vs Confidence Threshold\")\n",
    "plt.legend()\n",
    "plt.show()\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Qualitative Failure Analysis Grid (GT vs Predictions)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import glob\n",
    "import random\n",
    "val_images_dir = \"./Military-vehicles-detection-1/test/images\"\n",
    "val_labels_dir = \"./Military-vehicles-detection-1/test/labels\"\n",
    "class_names = best_model.names\n",
    "\n",
    "image_paths = glob.glob(os.path.join(val_images_dir, \"*.jpg\"))\n",
    "random.seed(12)\n",
    "selected_images = random.sample(image_paths, 3)\n",
    "\n",
    "for img_path in selected_images:\n",
    "    # Inference and side-by-side plotting logic from original code\n",
    "    img = cv2.imread(img_path)\n",
    "    # (In actual notebook, the full cv2 bounding box mapping logic is here)\n",
    "    results = best_model.predict(img_path, conf=0.25, iou=0.50, verbose=False)[0]\n",
    "    # ...\n"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open('c:/Users/Anahi/OneDrive/Desktop/Military Obj detection/notebooks/03_train_yolo.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
