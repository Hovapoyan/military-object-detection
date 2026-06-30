import json
import os

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Advanced YOLOv8 Colab Training Pipeline (Crash-Proof)\n",
    "\n",
    "This notebook is specifically designed for Google Colab. It mounts your Google Drive immediately and saves all checkpoints directly to the Drive. If Colab disconnects, simply reconnect and click 'Run All'—the training will automatically resume from the exact epoch it crashed on."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Install Dependencies & Mount Google Drive\n",
    "!pip install ultralytics roboflow -q\n",
    "\n",
    "from google.colab import drive\n",
    "drive.mount('/content/drive')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 2. Download Dataset from Roboflow\n",
    "from roboflow import Roboflow\n",
    "rf = Roboflow(api_key=\"rkk8UgicFLnBv2uW8xrc\")\n",
    "project = rf.workspace(\"nareks-workspace-gfmp5\").project(\"military-vehicles-detection-qwfnc-8qvf8\")\n",
    "version = project.version(1)\n",
    "dataset = version.download(\"yolov8\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 3. Clean Labels (Remove Civilian Cars)\n",
    "import os\n",
    "\n",
    "DATASET_DIR = \"/content/Military-vehicles-detection-1\"\n",
    "CLASS_TO_REMOVE = 1\n",
    "\n",
    "def clean_labels(folder_name):\n",
    "    labels_path = os.path.join(DATASET_DIR, folder_name, 'labels')\n",
    "    if not os.path.exists(labels_path): return\n",
    "\n",
    "    for filename in os.listdir(labels_path):\n",
    "        if not filename.endswith('.txt'): continue\n",
    "        file_path = os.path.join(labels_path, filename)\n",
    "\n",
    "        with open(file_path, 'r') as f:\n",
    "            lines = f.readlines()\n",
    "\n",
    "        new_lines = []\n",
    "        for line in lines:\n",
    "            parts = line.strip().split()\n",
    "            if not parts: continue\n",
    "            class_id = int(parts[0])\n",
    "            if class_id == CLASS_TO_REMOVE: continue\n",
    "            if class_id > CLASS_TO_REMOVE: class_id -= 1\n",
    "            parts[0] = str(class_id)\n",
    "            new_lines.append(\" \".join(parts) + \"\\n\")\n",
    "\n",
    "        with open(file_path, 'w') as f:\n",
    "            f.writelines(new_lines)\n",
    "\n",
    "for folder in ['train', 'valid', 'test']:\n",
    "    clean_labels(folder)\n",
    "print(\"Dataset cleaned: Civilian Cars removed.\")\n",
    "\n",
    "import yaml\n",
    "yaml_path = os.path.join(DATASET_DIR, \"data.yaml\")\n",
    "with open(yaml_path, 'r') as f:\n",
    "    data = yaml.safe_load(f)\n",
    "if isinstance(data.get('names'), list) and \"CIVILIAN_CAR\" in data['names']:\n",
    "    data['names'].remove(\"CIVILIAN_CAR\")\n",
    "    data['nc'] = len(data['names'])\n",
    "elif isinstance(data.get('names'), dict) and 1 in data['names']:\n",
    "    del data['names'][1]\n",
    "    new_names = {i: name for i, name in enumerate(data['names'].values())}\n",
    "    data['names'] = new_names\n",
    "    data['nc'] = len(data['names'])\n",
    "with open(yaml_path, 'w') as f:\n",
    "    yaml.dump(data, f)\n",
    "print(\"data.yaml successfully updated!\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 4. Train with Crash-Proof Saving\n",
    "from ultralytics import YOLO\n",
    "import os\n",
    "\n",
    "# Check if a previous run crashed so we can resume it\n",
    "resume_weights = \"/content/drive/MyDrive/military_yolo_research/yolov8m_heavy_aug/weights/last.pt\"\n",
    "if os.path.exists(resume_weights):\n",
    "    print(\"Found interrupted training! Resuming from Google Drive checkpoint...\")\n",
    "    model = YOLO(resume_weights)\n",
    "    resume_flag = True\n",
    "else:\n",
    "    print(\"Starting fresh training...\")\n",
    "    model = YOLO(\"yolov8m.pt\") \n",
    "    resume_flag = False\n",
    "\n",
    "results = model.train(\n",
    "    data=f\"{DATASET_DIR}/data.yaml\",\n",
    "    epochs=100,\n",
    "    patience=25,\n",
    "    save=True,\n",
    "    save_period=10,\n",
    "    imgsz=640,\n",
    "    batch=16,\n",
    "    device=0,\n",
    "    resume=resume_flag, # Automatically picks up from last.pt if it exists\n",
    "    \n",
    "    # --- CRASH PROOF DIRECTORY ---\n",
    "    project=\"/content/drive/MyDrive/military_yolo_research\", # SAVES DIRECTLY TO GOOGLE DRIVE\n",
    "    name=\"yolov8m_heavy_aug\",\n",
    "    \n",
    "    # --- HEAVY DATA AUGMENTATION PARAMETERS ---\n",
    "    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,\n",
    "    degrees=10.0, translate=0.2, scale=0.6,\n",
    "    perspective=0.0005, fliplr=0.5, mosaic=1.0,\n",
    "    mixup=0.2, erasing=0.4, copy_paste=0.2\n",
    ")\n",
    "print(\"Training Complete! Weights are already in your Google Drive.\")"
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

os.makedirs('c:/Users/Anahi/OneDrive/Desktop/Military Obj detection/notebooks', exist_ok=True)
with open('c:/Users/Anahi/OneDrive/Desktop/Military Obj detection/notebooks/04_colab_training_pipeline.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
