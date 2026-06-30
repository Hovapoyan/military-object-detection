import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Exploratory Data Analysis\n",
    "This notebook contains the extracted EDA from the original dataset, ensuring the data is ready for the Military Object Detection models."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "!pip install roboflow -q\n",
    "from roboflow import Roboflow\n",
    "import os\n",
    "\n",
    "# Ensure you place your API key here\n",
    "rf = Roboflow(api_key=os.environ.get('ROBOFLOW_API_KEY', 'YOUR_KEY_HERE'))\n",
    "project = rf.workspace('nareks-workspace-gfmp5').project('military-vehicles-detection-qwfnc-8qvf8')\n",
    "version = project.version(1)\n",
    "dataset = version.download('coco')\n",
    "DATASET_ROOT = dataset.location"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\n",
    "sys.path.append('../')\n",
    "from src.data.preprocessing import load_annotations_df, remove_civilian_cars, update_coco_json\n",
    "import seaborn as sns\n",
    "import matplotlib.pyplot as plt\n",
    "\n",
    "df_train_original, categories_dict_original, coco_train_original = load_annotations_df(DATASET_ROOT, 'train')\n",
    "df_valid_original, _, coco_valid_original = load_annotations_df(DATASET_ROOT, 'valid')\n",
    "df_test_original, _, coco_test_original = load_annotations_df(DATASET_ROOT, 'test')\n",
    "\n",
    "fig, axes = plt.subplots(1, 3, figsize=(18, 6))\n",
    "sns.countplot(data=df_train_original, x='category_id', ax=axes[0])\n",
    "axes[0].set_title('Category Distribution in Original Train Data')\n",
    "sns.countplot(data=df_valid_original, x='category_id', ax=axes[1])\n",
    "axes[1].set_title('Category Distribution in Original Validation Data')\n",
    "sns.countplot(data=df_test_original, x='category_id', ax=axes[2])\n",
    "axes[2].set_title('Category Distribution in Original Test Data')\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "splits_to_clean = [\n",
    "    ('train', '_annotations.coco.json', 'military_only_annotations.json'),\n",
    "    ('valid', '_annotations.coco.json', 'military_only_annotations.json'),\n",
    "    ('test', '_annotations.coco.json', 'military_only_annotations.json')\n",
    "]\n",
    "for split, original_json, cleaned_json in splits_to_clean:\n",
    "    src_path = os.path.join(DATASET_ROOT, split, original_json)\n",
    "    dst_path = os.path.join(DATASET_ROOT, split, cleaned_json)\n",
    "    if os.path.exists(src_path):\n",
    "        remove_civilian_cars(src_path, dst_path)\n"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Bounding Box Spatial Heatmap\n",
    "Proving the dataset does not suffer from center-bias."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from src.evaluation.visualization import plot_spatial_heatmap\n",
    "import json\n",
    "import numpy as np\n",
    "\n",
    "with open(os.path.join(DATASET_ROOT, 'train', 'military_only_annotations.json')) as f:\n",
    "    clean_data = json.load(f)\n",
    "    \n",
    "boxes = []\n",
    "for ann in clean_data['annotations']:\n",
    "    x, y, w, h = ann['bbox']\n",
    "    boxes.append([x, y, x+w, y+h])\n",
    "\n",
    "plot_spatial_heatmap(boxes, img_width=640, img_height=640)\n"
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

with open('c:/Users/Anahi/OneDrive/Desktop/Military Obj detection/notebooks/01_eda.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
