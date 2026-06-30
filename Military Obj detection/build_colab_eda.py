import json
import os

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Advanced Exploratory Data Analysis (EDA) - Colab Standalone\n",
    "This notebook performs EDA directly on Colab without needing local `src` files."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 1. Install Dependencies\n",
    "!pip install roboflow seaborn pandas matplotlib opencv-python -q"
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
    "import os\n",
    "\n",
    "rf = Roboflow(api_key=\"rkk8UgicFLnBv2uW8xrc\")\n",
    "project = rf.workspace(\"nareks-workspace-gfmp5\").project(\"military-vehicles-detection-qwfnc-8qvf8\")\n",
    "version = project.version(1)\n",
    "dataset = version.download(\"yolov8\")\n",
    "\n",
    "DATASET_DIR = \"/content/Military-vehicles-detection-1\""
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 3. Parse Labels into DataFrame\n",
    "import pandas as pd\n",
    "import yaml\n",
    "\n",
    "with open(f\"{DATASET_DIR}/data.yaml\", 'r') as f:\n",
    "    data_yaml = yaml.safe_load(f)\n",
    "\n",
    "if isinstance(data_yaml['names'], dict):\n",
    "    class_names = data_yaml['names']\n",
    "else:\n",
    "    class_names = {i: name for i, name in enumerate(data_yaml['names'])}\n",
    "\n",
    "data_records = []\n",
    "for split in ['train', 'valid', 'test']:\n",
    "    label_dir = os.path.join(DATASET_DIR, split, 'labels')\n",
    "    if not os.path.exists(label_dir): continue\n",
    "    for filename in os.listdir(label_dir):\n",
    "        if not filename.endswith('.txt'): continue\n",
    "        with open(os.path.join(label_dir, filename), 'r') as f:\n",
    "            for line in f.readlines():\n",
    "                parts = line.strip().split()\n",
    "                if not parts: continue\n",
    "                class_id = int(parts[0])\n",
    "                data_records.append({\n",
    "                    'split': split,\n",
    "                    'image_id': filename.replace('.txt', ''),\n",
    "                    'class_id': class_id,\n",
    "                    'class_name': class_names.get(class_id, f\"Unknown_{class_id}\"),\n",
    "                    'x_center': float(parts[1]),\n",
    "                    'y_center': float(parts[2]),\n",
    "                    'width': float(parts[3]),\n",
    "                    'height': float(parts[4])\n",
    "                })\n",
    "\n",
    "df = pd.DataFrame(data_records)\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 4. Visualize Class Imbalance\n",
    "import seaborn as sns\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "plt.figure(figsize=(12, 6))\n",
    "sns.countplot(data=df, x='class_name', order=df['class_name'].value_counts().index, palette='viridis')\n",
    "plt.title(\"Class Distribution in Dataset\")\n",
    "plt.xticks(rotation=45)\n",
    "plt.ylabel(\"Number of Bounding Boxes\")\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 5. Visualize Bounding Box Geometry\n",
    "plt.figure(figsize=(10, 8))\n",
    "sns.scatterplot(data=df, x='width', y='height', hue='class_name', alpha=0.5)\n",
    "plt.title(\"Bounding Box Width vs Height Distribution\")\n",
    "plt.xlabel(\"Normalized Width\")\n",
    "plt.ylabel(\"Normalized Height\")\n",
    "plt.show()"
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
with open('c:/Users/Anahi/OneDrive/Desktop/Military Obj detection/notebooks/01_eda_colab.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
