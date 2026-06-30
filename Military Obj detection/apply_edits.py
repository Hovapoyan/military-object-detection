import json
import os

notebook_path = r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\Military_DLproject.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells = nb.get("cells", [])

# We'll build a new list of cells to handle deletions and insertions
new_cells = []

# Helper to check if source contains a substring
def source_contains(cell, text):
    src = cell.get("source", [])
    if isinstance(src, list):
        src = "".join(src)
    return text in src

# Helper to replace text in source
def replace_in_source(cell, old, new):
    src = cell.get("source", [])
    if isinstance(src, list):
        src = "".join(src)
    cell["source"] = src.replace(old, new).splitlines(keepends=True)

# Iterate through original cells
for i, cell in enumerate(cells):
    src = cell.get("source", [])
    if isinstance(src, list):
        src_str = "".join(src)
    else:
        src_str = src

    # Task: Remove hardcoded Roboflow API key
    if source_contains(cell, "api_key=\"rkk8UgicFLnBv2uW8xrc\""):
        replace_in_source(cell, "api_key=\"rkk8UgicFLnBv2uW8xrc\"", "api_key=os.environ.get(\"ROBOFLOW_API_KEY\", \"YOUR_KEY_HERE\") # TODO: Insert your API key here")

    # Task: Fix NUM_CLASSES
    if source_contains(cell, "NUM_CLASSES = 6"):
        replace_in_source(cell, "NUM_CLASSES = 6\n", "")

    # Task: Add class balance check
    if source_contains(cell, "df_train_remapped['category_id'].unique()"):
        new_cells.append(cell)
        
        # Insert markdown and code cell for balance check
        new_cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": ["### Class Balance Check\n", "Let's check the distribution of the 5 remaining classes to see if any are rare."]
        })
        new_cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["# Print exact counts per class\n", "print(df_train_remapped['category_id'].value_counts().sort_index())"]
        })
        continue

    # Task: Delete obsolete cells
    # We can skip them based on unique content
    if source_contains(cell, "train_images_list = []") and source_contains(cell, "train_targets_list = []"):
        continue # skip cell 42
    if source_contains(cell, "# for img_id in train_ids:") and source_contains(cell, "#     target[\"image_id\"] = torch.tensor([img_id])"):
        continue # skip cell 43
    if source_contains(cell, "# train_dataset = list(zip(train_images_list, train_targets_list))"):
        continue # skip cell 44
    if source_contains(cell, "# # Пропиши сюда пути к валидации") and source_contains(cell, "# val_dataset = list(zip(val_images_list, val_targets_list))"):
        continue # skip cell 45
    if source_contains(cell, "# # ШАГ 3.5: СБОРКА ТЕСТОВОГО ДАТАСЕТА ЗАРАНЕЕ"):
        continue # skip cell 46
    if cell.get("cell_type") == "markdown" and src_str.count(".\n\n") > 5:
        continue # skip cell 47 (dots)
    if source_contains(cell, "# 3. The Training Loop\nNUM_EPOCHS = 10"):
        continue # skip cell 54 (old training loop)
    if source_contains(cell, "checkpoint_file = 'checkpoint_epoch_4.pth'"):
        continue # skip cell 55 (manual resume)

    # Task: Training loop updates (Cell 56)
    if source_contains(cell, "avg_val_loss < best_val_loss:"):
        # Add comment for validation step
        replace_in_source(cell, "    # === VALIDATION STEP ===", "    # === VALIDATION STEP ===\n    # Note: We INTENTIONALLY leave the model in train() mode under torch.no_grad()\n    # so that Faster R-CNN returns the loss dictionary instead of predictions.")
        
        # Save best model to Drive
        replace_in_source(cell, "torch.save({'model_state_dict': model.state_dict(), 'history': history}, \"faster_rcnn_best.pth\")", "torch.save({'model_state_dict': model.state_dict(), 'history': history}, os.path.join(checkpoint_dir, \"faster_rcnn_best.pth\"))")
        
        # Adding AMP and LR warmup
        # We will prepend the flags and add AMP scaling
        amp_code = """
USE_AMP = True        # Optional: Set to False to disable Mixed Precision Training
USE_LR_WARMUP = True  # Optional: Set to False to disable linear LR warmup

if USE_AMP:
    scaler = torch.cuda.amp.GradScaler()
else:
    scaler = None

if USE_LR_WARMUP:
    warmup_iters = min(1000, len(train_loader) - 1)
    lr_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, total_iters=warmup_iters)
"""
        replace_in_source(cell, "# --- Check and load latest checkpoint ---", amp_code + "\n# --- Check and load latest checkpoint ---")
        
        # Add warmup step
        warmup_step_code = """
        if USE_LR_WARMUP and epoch == 0:
            lr_warmup.step()
"""
        replace_in_source(cell, "train_loss_epoch += losses.item()", "train_loss_epoch += losses.item()\n" + warmup_step_code)

        # Add AMP
        replace_in_source(cell, "loss_dict = model(images, targets)", "if USE_AMP:\n            with torch.cuda.amp.autocast():\n                loss_dict = model(images, targets)\n        else:\n            loss_dict = model(images, targets)")
        
        # In AMP, backprop uses scaler
        replace_in_source(cell, "losses.backward()\n        optimizer.step()", """if USE_AMP:
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            optimizer.step()""")

    # Data augmentation in COCODataset (Cell 50)
    if source_contains(cell, "class COCODetectionDataset(Dataset):") and source_contains(cell, "def collate_fn(batch):"):
        # We replace the __getitem__ to include basic augmentation
        replace_in_source(cell, "class COCODetectionDataset(Dataset):", "USE_AUGMENTATION = True # Set to False to disable data augmentation\n\nclass COCODetectionDataset(Dataset):")
        
        aug_logic = """
        # Basic Horizontal Flip Augmentation
        if USE_AUGMENTATION and torch.rand(1).item() > 0.5:
            # Flip image
            img_tensor = F.hflip(img_tensor)
            # Flip boxes
            if len(boxes) > 0:
                width = img_tensor.shape[2]
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        """
        replace_in_source(cell, "# Handle edge case: images with no objects", aug_logic + "\n        # Handle edge case: images with no objects")
        
    new_cells.append(cell)

# Task: Add Test-Set Evaluation Cell
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": ["## Test-Set Evaluation\n", "Let's evaluate the model on the test set using Mean Average Precision (mAP)."]
})
eval_code = """import torch
import os
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm.auto import tqdm

# Load best model
best_model_path = os.path.join(checkpoint_dir, "faster_rcnn_best.pth")
if os.path.exists(best_model_path):
    print(f"Loading best model from {best_model_path}")
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    print("No best model found. Using current model weights.")

model.eval() # Set to evaluation mode

metric = MeanAveragePrecision()

print("Evaluating on test set...")
with torch.no_grad():
    for images, targets in tqdm(test_loader):
        images = list(img.to(device) for img in images)
        
        # Predictions
        preds = model(images)
        
        # Move preds to cpu to save VRAM and match torchmetrics expectation
        preds = [{k: v.cpu() for k, v in t.items()} for t in preds]
        targets = [{k: v.cpu() for k, v in t.items()} for t in targets]
        
        metric.update(preds, targets)

# Compute metrics
results = metric.compute()
print(f"mAP: {results['map']:.4f}")
print(f"mAP@0.50: {results['map_50']:.4f}")
print(f"mAP@0.75: {results['map_75']:.4f}")
"""
new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": eval_code.splitlines(keepends=True)
})

# Markdown interpreting the numbers
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": ["### Metrics Interpretation\n", "- **mAP**: The Mean Average Precision across all IoU thresholds (0.50 to 0.95). It provides a comprehensive measure of detection performance.\n", "- **mAP@0.50**: The mAP computed at a single IoU threshold of 0.50. This is typically higher and represents standard object detection accuracy."]
})

# Task: Inference / Visualization Cell
new_cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": ["## Inference & Visualization\n", "Run the best model on a few random test images and visualize the predicted bounding boxes."]
})
viz_code = """import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import random

# Ensure model is in eval mode
model.eval()

# Class mapping (from contiguous IDs back to names)
CLASS_NAMES = {
    1: 'ARMOREED_CAR',
    2: 'ICV',
    3: 'PERSON',
    4: 'TANK',
    5: 'TRUCK'
}

# Select 6 random images from test_dataset
num_images = 6
random_indices = random.sample(range(len(test_dataset)), min(num_images, len(test_dataset)))

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

SCORE_THRESHOLD = 0.5

with torch.no_grad():
    for i, idx in enumerate(random_indices):
        img_tensor, _ = test_dataset[idx]
        
        # Make prediction
        pred = model([img_tensor.to(device)])[0]
        
        # Convert image tensor to numpy for plotting
        img_np = img_tensor.permute(1, 2, 0).numpy()
        
        ax = axes[i]
        ax.imshow(img_np)
        ax.axis('off')
        
        boxes = pred['boxes'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        
        # Filter by threshold and draw
        keep_idx = scores > SCORE_THRESHOLD
        for box, score, label in zip(boxes[keep_idx], scores[keep_idx], labels[keep_idx]):
            xmin, ymin, xmax, ymax = box
            class_name = CLASS_NAMES.get(label, "Unknown")
            
            rect = patches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            ax.text(xmin, ymin - 5, f'{class_name} {score:.2f}', color='red', fontsize=10, weight='bold', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', pad=1))
            
plt.tight_layout()
plt.show()
"""
new_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": viz_code.splitlines(keepends=True)
})

# Save new notebook
nb["cells"] = new_cells
with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook updated successfully.")
