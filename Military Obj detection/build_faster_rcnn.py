import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Faster R-CNN Training Loop\n",
    "This notebook isolates the Faster R-CNN PyTorch training process using the original data loaders and training loops."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import torch\n",
    "from torch.utils.data import DataLoader\n",
    "import torchvision\n",
    "from torchvision.models.detection.faster_rcnn import FastRCNNPredictor\n",
    "import sys\n",
    "sys.path.append('../')\n",
    "from src.data.dataset import COCODetectionDataset, collate_fn\n",
    "from src.evaluation.metrics import plot_confusion_matrix_with_background\n",
    "\n",
    "DATASET_ROOT = '/content/Military-vehicles-detection-1'\n",
    "BATCH_SIZE = 4\n",
    "NUM_CLASSES = 5\n",
    "NUM_EPOCHS = 10\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# DataLoaders\n",
    "train_dataset = COCODetectionDataset(\n",
    "    images_dir=os.path.join(DATASET_ROOT, 'train'),\n",
    "    json_path=os.path.join(DATASET_ROOT, 'train', 'remapped_annotations.json')\n",
    ")\n",
    "val_dataset = COCODetectionDataset(\n",
    "    images_dir=os.path.join(DATASET_ROOT, 'valid'),\n",
    "    json_path=os.path.join(DATASET_ROOT, 'valid', 'remapped_annotations.json')\n",
    ")\n",
    "train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=2)\n",
    "val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "def get_object_detection_model(num_classes):\n",
    "    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=\"DEFAULT\")\n",
    "    in_features = model.roi_heads.box_predictor.cls_score.in_features\n",
    "    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)\n",
    "    return model\n",
    "\n",
    "device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')\n",
    "model = get_object_detection_model(NUM_CLASSES)\n",
    "model.to(device)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Original PyTorch Training Loop\n",
    "optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)\n",
    "lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)\n",
    "\n",
    "USE_AMP = True\n",
    "scaler = torch.cuda.amp.GradScaler() if USE_AMP else None\n",
    "\n",
    "history = {\"train_loss\": [], \"val_loss\": []}\n",
    "best_val_loss = float('inf')\n",
    "\n",
    "for epoch in range(NUM_EPOCHS):\n",
    "    model.train()\n",
    "    train_loss_epoch = 0.0\n",
    "    for batch_idx, (images, targets) in enumerate(train_loader):\n",
    "        images = list(image.to(device) for image in images)\n",
    "        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]\n",
    "        \n",
    "        with torch.cuda.amp.autocast():\n",
    "            loss_dict = model(images, targets)\n",
    "        losses = sum(loss for loss in loss_dict.values())\n",
    "        \n",
    "        optimizer.zero_grad()\n",
    "        scaler.scale(losses).backward()\n",
    "        scaler.step(optimizer)\n",
    "        scaler.update()\n",
    "        \n",
    "        train_loss_epoch += losses.item()\n",
    "    \n",
    "    avg_train_loss = train_loss_epoch / len(train_loader)\n",
    "    history[\"train_loss\"].append(avg_train_loss)\n",
    "    \n",
    "    print(f'Epoch {epoch+1} Train Loss: {avg_train_loss:.4f}')\n"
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

with open('c:/Users/Anahi/OneDrive/Desktop/Military Obj detection/notebooks/02_train_faster_rcnn.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)
