import json
import os

notebook_path = r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\Military_DLproject.ipynb"

# The 4 cell blocks
cell1_code = """import os
import json

def filter_civilian_cars(input_json_path, output_json_path):
    if not os.path.exists(input_json_path):
        print(f"File not found: {input_json_path}")
        return
        
    with open(input_json_path, 'r') as f:
        coco_data = json.load(f)

    # 1. Filter categories
    new_categories = [cat for cat in coco_data['categories'] if cat['id'] != 2]

    # 2. Filter annotations
    filtered_annotations = [
        ann for ann in coco_data['annotations'] if ann['category_id'] != 2
    ]

    # 3. Filter images (keep only those with at least one remaining annotation)
    keep_image_ids = set(ann['image_id'] for ann in filtered_annotations)
    filtered_images = [
        img for img in coco_data['images'] if img['id'] in keep_image_ids
    ]

    # Reconstruct COCO JSON
    filtered_coco = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "categories": new_categories,
        "images": filtered_images,
        "annotations": filtered_annotations
    }

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

    with open(output_json_path, 'w') as f:
        json.dump(filtered_coco, f, indent=4)
        
    print(f"Filtered data saved to {output_json_path}")
    print(f"Remaining images: {len(filtered_images)}")

# Example Execution:
# filter_civilian_cars('train/_annotations.coco.json', 'train/_annotations_filtered.coco.json')
# filter_civilian_cars('valid/_annotations.coco.json', 'valid/_annotations_filtered.coco.json')
"""

cell2_code = """import torch
from torchvision.datasets import CocoDetection
from torch.utils.data import DataLoader
import torchvision.transforms.functional as F

class CustomCocoDataset(CocoDetection):
    def __init__(self, root, annFile, transforms=None):
        super().__init__(root, annFile)
        self.transforms = transforms

    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)
        img = F.to_tensor(img)
        
        boxes = []
        labels = []
        
        for obj in target:
            xmin, ymin, w, h = obj['bbox']
            boxes.append([xmin, ymin, xmin + w, ymin + h])
            labels.append(obj['category_id'])
            
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)
            
        target_dict = {}
        target_dict["boxes"] = boxes
        target_dict["labels"] = labels
        target_dict["image_id"] = torch.tensor([self.ids[idx]])
        
        if self.transforms is not None:
            img, target_dict = self.transforms(img, target_dict)

        return img, target_dict

def collate_fn(batch):
    return tuple(zip(*batch))

# train_dataset = CustomCocoDataset(root='train/', annFile='train/_annotations_filtered.coco.json')
# val_dataset = CustomCocoDataset(root='valid/', annFile='valid/_annotations_filtered.coco.json')
# train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
# val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
"""

cell3_code = """import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_model(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model

NUM_CLASSES = 6
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

model = get_model(NUM_CLASSES)
model.to(device)

print(f"Model initialized with {NUM_CLASSES} classes and moved to {device}.")
"""

cell4_code = """import os
import torch

NUM_EPOCHS = 10
CHECKPOINT_PATH = '/content/drive/MyDrive/my_models/full_checkpoint.pth'

optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.005, momentum=0.9, weight_decay=0.0005)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

train_losses = []
val_losses = []
start_epoch = 0

if os.path.exists(CHECKPOINT_PATH):
    print(f"Found checkpoint at {CHECKPOINT_PATH}. Resuming training...")
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if scheduler and checkpoint.get('scheduler_state_dict'):
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        start_epoch = checkpoint['epoch'] + 1
        train_losses = checkpoint.get('loss_history', [])
        val_losses = checkpoint.get('val_loss_history', [])
        print(f"Successfully loaded! Resuming from epoch {start_epoch}")
    except Exception as e:
        print(f"Error loading checkpoint: {e}. Starting from scratch.")
else:
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    print("No checkpoint found. Starting from scratch.")

for epoch in range(start_epoch, NUM_EPOCHS):
    print(f"\\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
    
    model.train()
    epoch_train_loss = 0.0
    
    # for batch_idx, (images, targets) in enumerate(train_loader):
    #     images = list(img.to(device) for img in images)
    #     targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    #     loss_dict = model(images, targets)
    #     losses = sum(loss for loss in loss_dict.values())
    #     optimizer.zero_grad()
    #     losses.backward()
    #     optimizer.step()
    #     epoch_train_loss += losses.item()
    
    epoch_val_loss = 0.0
    with torch.no_grad():
        # for images, targets in val_loader:
        #     images = list(img.to(device) for img in images)
        #     targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        #     loss_dict = model(images, targets)
        #     losses = sum(loss for loss in loss_dict.values())
        #     epoch_val_loss += losses.item()
        pass
        
    if scheduler:
        scheduler.step()
        
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss_history': train_losses,
        'val_loss_history': val_losses,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"[✓] Checkpoint saved successfully for epoch {epoch+1}")
"""

def create_code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True)
    }

def create_md_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True)
    }

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Append to the end
nb.setdefault("cells", []).extend([
    create_md_cell("# --- MODULAR REFACTORED PIPELINE --- \n(Added for easy export to .py script)"),
    create_md_cell("## Cell 1: Data Filtering Logic"),
    create_code_cell(cell1_code),
    create_md_cell("## Cell 2: PyTorch Dataset & DataLoaders"),
    create_code_cell(cell2_code),
    create_md_cell("## Cell 3: Model Initialization"),
    create_code_cell(cell3_code),
    create_md_cell("## Cell 4: Training Loop with Checkpointing"),
    create_code_cell(cell4_code)
])

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Appended cells successfully.")
