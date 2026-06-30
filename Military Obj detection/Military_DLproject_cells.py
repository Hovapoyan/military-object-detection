# --- Cell 0 ---
from google.colab import drive
import os

# Монтируем диск (появится окно, где нужно дать разрешение)
drive.mount('/content/drive')

# Создаем папку для сохранений на твоем Диске
checkpoint_dir = '/content/drive/MyDrive/ml_checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)

# --- Cell 1 ---
# Install the roboflow library to download the dataset
!pip install roboflow -q

# --- Cell 2 ---
from roboflow import Roboflow
import os

rf = Roboflow(api_key=os.environ.get("ROBOFLOW_API_KEY", "YOUR_KEY_HERE")) # TODO: Insert your API key here

project = rf.workspace("nareks-workspace-gfmp5").project("military-vehicles-detection-qwfnc-8qvf8")

# Download the dataset for a specific version in COCO JSON format
version = project.version(1)
dataset = version.download("coco")
 # Storing the root directory of the downloaded dataset
DATASET_ROOT = dataset.location

# --- Cell 3 ---
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import numpy as np
import random

# Function to load COCO JSON and return annotations DataFrame
def load_annotations_df(split_name, json_filename='_annotations.coco.json'):
    json_path = os.path.join(DATASET_ROOT, split_name, json_filename)
    if not os.path.exists(json_path):
        print(f"Error: Annotation file not found at {json_path}")
        return pd.DataFrame(), {}, {}
    with open(json_path, 'r') as f:
        coco_data = json.load(f)
    annotations_list = coco_data['annotations']
    categories_dict = {cat['id']: cat['name'] for cat in coco_data['categories']}
    return pd.DataFrame(annotations_list), categories_dict, coco_data

# Load original datasets
df_train_original, categories_dict_original, coco_train_original = load_annotations_df('train')
df_valid_original, _, coco_valid_original = load_annotations_df('valid')
df_test_original, _, coco_test_original = load_annotations_df('test')

print(f"Total annotations in original train data: {len(df_train_original)}")
print(f"Total images in original train data: {len(coco_train_original['images'])}")

print(f"Total annotations in original validation data: {len(df_valid_original)}")
print(f"Total images in original validation data: {len(coco_valid_original['images'])}")

print(f"Total annotations in original test data: {len(df_test_original)}")
print(f"Total images in original test data: {len(coco_test_original['images'])}")

# --- Cell 4 ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Train data distribution
sns.countplot(data=df_train_original, x='category_id', ax=axes[0])
axes[0].set_title('Category Distribution in Original Train Data')
axes[0].set_xlabel('Category ID')
axes[0].set_ylabel('Count')

# Validation data distribution
sns.countplot(data=df_valid_original, x='category_id', ax=axes[1])
axes[1].set_title('Category Distribution in Original Validation Data')
axes[1].set_xlabel('Category ID')
axes[1].set_ylabel('Count')

# Test data distribution
sns.countplot(data=df_test_original, x='category_id', ax=axes[2])
axes[2].set_title('Category Distribution in Original Test Data')
axes[2].set_xlabel('Category ID')
axes[2].set_ylabel('Count')

plt.tight_layout()
plt.show()

# --- Cell 5 ---


# --- Cell 6 ---
def show_dataset_grid(dataset_root, split_name, json_filename, num_images, rows, cols):
    split_dir = os.path.join(dataset_root, split_name)
    json_path = os.path.join(split_dir, json_filename)

    if not os.path.exists(json_path):
        print(f"Error: Annotation file not found at {json_path}")
        return

    with open(json_path, 'r') as f:
        coco_data = json.load(f)

    categories_dict = {cat['id']: cat['name'] for cat in coco_data['categories']}

    available_images = coco_data['images']
    if len(available_images) == 0:
        print(f"No images found in {split_name.upper()} split (using {json_filename}).")
        return

    if len(available_images) < num_images:
        num_images = len(available_images)
    random_images = random.sample(available_images, num_images)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if num_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    print(f"Displaying {num_images} images from {split_name.upper()} split (using {json_filename}):")

    for i, img_info in enumerate(random_images):
        img_id = img_info['id']
        img_name = img_info['file_name']
        img_path = os.path.join(split_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            axes[i].text(0.5, 0.5, f"Error loading image:\n{img_name}", ha='center', va='center')
            axes[i].axis('off')
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Draw annotations for the current image
        annotations_for_image = [ann for ann in coco_data['annotations'] if ann['image_id'] == img_id]

        if not annotations_for_image:
             # If no annotations, just show the image
             axes[i].imshow(image)
             axes[i].set_title(f"ID: {img_id}\n(No annotations)", fontsize=9)
        else:
            for ann in annotations_for_image:
                x, y, w, h = ann['bbox']
                x, y, w, h = int(x), int(y), int(w), int(h)
                category_name = categories_dict.get(ann['category_id'], "Unknown")

                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2) # Green bounding box
                cv2.putText(image, category_name, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            axes[i].imshow(image)
            axes[i].set_title(f"ID: {img_id}", fontsize=9)

        axes[i].axis('off')

    for j in range(i + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()

# Display 6 random images from the original training data
show_dataset_grid(DATASET_ROOT, 'train', '_annotations.coco.json', num_images=6, rows=2, cols=3)

# --- Cell 7 ---
def remove_civilian_cars(json_path, output_path):
    with open(json_path, 'r') as f:
        coco_data = json.load(f)

    # 1. Filter categories: remove 'CIVILIAN_CAR' (id=2)
    new_categories = [cat for cat in coco_data['categories'] if cat['id'] != 2]

    # 2. Filter annotations: remove all bounding boxes for civilian cars
    new_annotations = [ann for ann in coco_data['annotations'] if ann['category_id'] != 2]

    # Collect IDs of images that still have at least one useful military annotation
    keep_image_ids = set(ann['image_id'] for ann in new_annotations)

    # 3. Filter images: keep only those that contain military objects
    new_images = [img for img in coco_data['images'] if img['id'] in keep_image_ids]

    # Filter annotations one last time to ensure no 'orphan' annotations remain for removed images
    final_annotations = [ann for ann in new_annotations if ann['image_id'] in keep_image_ids]

    # Construct the new COCO JSON structure
    new_coco = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "categories": new_categories,
        "images": new_images,
        "annotations": final_annotations
    }

    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(new_coco, f, indent=4) # Use indent for readability

    print(f"Cleaned file: {os.path.basename(json_path)}")
    print(f"  Remaining images with military objects: {len(new_images)}")
    print(f"  Remaining military bounding boxes: {len(final_annotations)}\n")

# Define paths for original and cleaned JSON files
splits_to_clean = [
    ('train', '_annotations.coco.json', 'military_only_annotations.json'),
    ('valid', '_annotations.coco.json', 'military_only_annotations.json'),
    ('test', '_annotations.coco.json', 'military_only_annotations.json')
]

print("Starting data cleaning process...")
for split, original_json, cleaned_json in splits_to_clean:
    src_path = os.path.join(DATASET_ROOT, split, original_json)
    dst_path = os.path.join(DATASET_ROOT, split, cleaned_json)
    if os.path.exists(src_path):
        remove_civilian_cars(src_path, dst_path)
    else:
        print(f"Original annotation file not found: {src_path}")
print("Data cleaning complete.")

# --- Cell 8 ---
# Load cleaned datasets
df_train_cleaned, _, coco_train_cleaned = load_annotations_df('train', json_filename='military_only_annotations.json')
df_valid_cleaned, _, coco_valid_cleaned = load_annotations_df('valid', json_filename='military_only_annotations.json')
df_test_cleaned, _, coco_test_cleaned = load_annotations_df('test', json_filename='military_only_annotations.json')

print(f"Total annotations in cleaned train data: {len(df_train_cleaned)}")
print(f"Total images in cleaned train data: {len(coco_train_cleaned['images'])}")

print(f"Total annotations in cleaned validation data: {len(df_valid_cleaned)}")
print(f"Total images in cleaned validation data: {len(coco_valid_cleaned['images'])}")

print(f"Total annotations in cleaned test data: {len(df_test_cleaned)}")
print(f"Total images in cleaned test data: {len(coco_test_cleaned['images'])}")


# --- Cell 9 ---
print(len(coco_train_original['images']) - len(coco_train_cleaned['images']))
print(len(coco_valid_original['images']) - len(coco_valid_cleaned['images']))
print(len(coco_test_original['images']) - len(coco_test_cleaned['images']))

# --- Cell 10 ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Cleaned Train data distribution
sns.countplot(data=df_train_cleaned, x='category_id', ax=axes[0])
axes[0].set_title('Category Distribution in Cleaned Train Data')
axes[0].set_xlabel('Category ID')
axes[0].set_ylabel('Count')

# Cleaned Validation data distribution
sns.countplot(data=df_valid_cleaned, x='category_id', ax=axes[1])
axes[1].set_title('Category Distribution in Cleaned Validation Data')
axes[1].set_xlabel('Category ID')
axes[1].set_ylabel('Count')

# Cleaned Test data distribution
sns.countplot(data=df_test_cleaned, x='category_id', ax=axes[2])
axes[2].set_title('Category Distribution in Cleaned Test Data')
axes[2].set_xlabel('Category ID')
axes[2].set_ylabel('Count')

plt.tight_layout()
plt.show()

# --- Cell 11 ---
df_train_cleaned['category_id'].unique()

# --- Cell 12 ---
original_category_ids = sorted(list(categories_dict_original.keys()))

# Exclude 'CIVILIAN_CAR' (id=2)
valid_original_ids = [cat_id for cat_id in original_category_ids if categories_dict_original[cat_id] != 'CIVILIAN_CAR' and categories_dict_original[cat_id] != 'military']

# Create the new contiguous mapping
new_category_mapping = {old_id: new_id for new_id, old_id in enumerate(valid_original_ids,start = 1)}

# Create the list of new category information for COCO JSON
new_categories_list = []
for old_id in valid_original_ids:
    new_id = new_category_mapping[old_id]
    original_name = categories_dict_original[old_id]
    new_categories_list.append({
        'id': new_id,
        'name': original_name,
        'supercategory': 'military_vehicle' # Assuming a common supercategory for all military objects
    })

print("Original Category Dictionary:", categories_dict_original)
print("Valid Original IDs (excluding CIVILIAN_CAR):", valid_original_ids)
print("New Category Mapping:", new_category_mapping)
print("New Categories List (for COCO JSON):")
for cat in new_categories_list:
    print(cat)

# --- Cell 13 ---
def update_coco_json(json_path, new_category_mapping, new_categories_list, output_filename='remapped_annotations.json'):
    """
    Updates category_ids in annotations and the categories list in a COCO JSON file.

    Args:
        json_path (str): Path to the original COCO JSON file.
        new_category_mapping (dict): Dictionary mapping old category IDs to new contiguous IDs.
        new_categories_list (list): List of dictionaries for the new categories structure.
        output_filename (str): Name of the output JSON file. Will be saved in the same directory.
    """
    with open(json_path, 'r') as f:
        coco_data = json.load(f)

    # Update annotations with new category_ids
    updated_annotations = []
    for ann in coco_data['annotations']:
        old_cat_id = ann['category_id']
        if old_cat_id in new_category_mapping:
            ann['category_id'] = new_category_mapping[old_cat_id]
            updated_annotations.append(ann)
        # else: Annotation for a civilian car (id=2) that was previously removed
        # should not be added back, so we implicitly filter it out here if it somehow remained.

    # Update categories list
    coco_data['categories'] = new_categories_list
    coco_data['annotations'] = updated_annotations

    # Construct output path
    output_dir = os.path.dirname(json_path)
    output_path = os.path.join(output_dir, output_filename)

    # Save the modified JSON data
    with open(output_path, 'w') as f:
        json.dump(coco_data, f, indent=4)

    print(f"Updated COCO JSON saved to: {output_path}")

print("update_coco_json function defined.")

# --- Cell 14 ---
print("Starting COCO JSON remapping...")
splits_to_remap = [
    ('train', 'military_only_annotations.json', 'remapped_annotations.json'),
    ('valid', 'military_only_annotations.json', 'remapped_annotations.json'),
    ('test', 'military_only_annotations.json', 'remapped_annotations.json')
]

for split, original_cleaned_json, remapped_json_output in splits_to_remap:
    json_path = os.path.join(DATASET_ROOT, split, original_cleaned_json)
    output_path = os.path.join(DATASET_ROOT, split, remapped_json_output) # Redundant, as function saves in same dir

    if os.path.exists(json_path):
        update_coco_json(json_path, new_category_mapping, new_categories_list, output_filename=remapped_json_output)
    else:
        print(f"Cleaned annotation file not found: {json_path}")

print("COCO JSON remapping complete.")

# --- Cell 15 ---
with open('/content/Military-vehicles-detection-1/train/remapped_annotations.json', 'r') as f:
        coco_data_new = json.load(f)
coco_data_new['annotations']
newdf = pd.DataFrame(coco_data_new['annotations'])
newdf.category_id.unique()

# --- Cell 16 ---
df_train_remapped, categories_dict_remapped, coco_train_remapped = load_annotations_df('train', json_filename='remapped_annotations.json')
df_valid_remapped, _, coco_valid_remapped = load_annotations_df('valid', json_filename='remapped_annotations.json')
df_test_remapped, _, coco_test_remapped = load_annotations_df('test', json_filename='remapped_annotations.json')

print("Remapped Train Data Categories:", categories_dict_remapped)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Remapped Train data distribution
sns.countplot(data=df_train_remapped, x='category_id', ax=axes[0])
axes[0].set_title('Category Distribution in Remapped Train Data')
axes[0].set_xlabel('Category ID')
axes[0].set_ylabel('Count')

# Remapped Validation data distribution
sns.countplot(data=df_valid_remapped, x='category_id', ax=axes[1])
axes[1].set_title('Category Distribution in Remapped Validation Data')
axes[1].set_xlabel('Category ID')
axes[1].set_ylabel('Count')

# Remapped Test data distribution
sns.countplot(data=df_test_remapped, x='category_id', ax=axes[2])
axes[2].set_title('Category Distribution in Remapped Test Data')
axes[2].set_xlabel('Category ID')
axes[2].set_ylabel('Count')

plt.tight_layout()
plt.show()

# --- Cell 17 ---
# Print exact counts per class
print(df_train_remapped['category_id'].value_counts().sort_index())

# --- Cell 18 ---

# Display 6 random images from the cleaned training data
show_dataset_grid(DATASET_ROOT, 'train', 'military_only_annotations.json', num_images=6, rows=2, cols=3)

# --- Cell 19 ---
train_images = os.path.join(DATASET_ROOT, 'train')
train_json = os.path.join(DATASET_ROOT, 'train', 'remapped_annotations.json')

valid_images = os.path.join(DATASET_ROOT, 'valid')
valid_json = os.path.join(DATASET_ROOT, 'valid', 'remapped_annotations.json')

test_images = os.path.join(DATASET_ROOT, 'test')
test_json = os.path.join(DATASET_ROOT, 'test', 'remapped_annotations.json')

# --- Cell 20 ---
NUM_CLASSES = 5
NUM_EPOCHS = 10
BATCH_SIZE = 4

# --- Cell 21 ---
from pycocotools.coco import COCO

train_coco = COCO(train_json)
train_ids = list(train_coco.imgs.keys())

# --- Cell 22 ---


# --- Cell 23 ---
import os
import torch
from torch.utils.data import Dataset, DataLoader
from pycocotools.coco import COCO
from PIL import Image
import torchvision.transforms.functional as F

class COCODetectionDataset(Dataset):
    def __init__(self, images_dir, json_path):
        self.images_dir = images_dir
        self.coco = COCO(json_path)
        self.ids = list(self.coco.imgs.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]

        # 1. Get image path
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.images_dir, img_info['file_name'])

        # 2. Read image and convert to tensor
        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img_pil)

        # 3. Read COCO annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        for ann in anns:
            # Your exact COCO to Faster R-CNN conversion logic
            x_min, y_min, width, height = ann['bbox']
            x_max = x_min + width
            y_max = y_min + height

            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(ann['category_id'])

        # Handle edge case: images with no objects
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)

        # 4. Pack into target dictionary
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([img_id])

        return img_tensor, target

# --- Cell 24 ---
import os
import torch
from torch.utils.data import Dataset, DataLoader
from pycocotools.coco import COCO
from PIL import Image
import torchvision.transforms.functional as F

USE_AUGMENTATION = True # Set to False to disable data augmentation

class COCODetectionDataset(Dataset):
    def __init__(self, images_dir, json_path):
        self.images_dir = images_dir
        self.coco = COCO(json_path)
        self.ids = list(self.coco.imgs.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]

        # 1. Get image path
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.images_dir, img_info['file_name'])

        # 2. Read image and convert to tensor
        img_pil = Image.open(img_path).convert("RGB")
        img_tensor = F.to_tensor(img_pil)

        # 3. Read COCO annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        for ann in anns:
            # Your exact COCO to Faster R-CNN conversion logic
            x_min, y_min, width, height = ann['bbox']
            x_max = x_min + width
            y_max = y_min + height

            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(ann['category_id'])

        
        # Basic Horizontal Flip Augmentation
        if USE_AUGMENTATION and torch.rand(1).item() > 0.5:
            # Flip image
            img_tensor = F.hflip(img_tensor)
            # Flip boxes
            if len(boxes) > 0:
                width = img_tensor.shape[2]
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        
        # Handle edge case: images with no objects
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)

        # 4. Pack into target dictionary
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([img_id])

        return img_tensor, target

# Constants from your script
# DATASET_ROOT = "path/to/your/dataset" # Update this -- REMOVED THIS LINE
BATCH_SIZE = 4

# Custom collate function for object detection
def collate_fn(batch):
    return tuple(zip(*batch))

# 1. Instantiate the Datasets (This takes almost 0 RAM)
train_dataset = COCODetectionDataset(
    images_dir=os.path.join(DATASET_ROOT, 'train'),
    json_path=os.path.join(DATASET_ROOT, 'train', 'remapped_annotations.json')
)

val_dataset = COCODetectionDataset(
    images_dir=os.path.join(DATASET_ROOT, 'valid'),
    json_path=os.path.join(DATASET_ROOT, 'valid', 'remapped_annotations.json')
)

test_dataset = COCODetectionDataset(
    images_dir=os.path.join(DATASET_ROOT, 'test'),
    json_path=os.path.join(DATASET_ROOT, 'test', 'remapped_annotations.json')
)

# 2. Create the DataLoaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=2)

print(f"DataLoaders ready! Training batches: {len(train_loader)}")

# --- Cell 25 ---
type(train_loader)

# --- Cell 26 ---
# (tuple)
#  │
#  ├── [0] img_tensor ───> Tensor[3, H, W] (values in range (0.0, 1.0))
#  │
#  └── [1] target ───────> (dictionary)
#                           │
#                           ├── "boxes"    ───> Tensor[N, 4] (coordinates x1, y1, x2, y2)
#                           ├── "labels"   ───> Tensor[N]    (objects classes ID)
#                           └── "image_id" ───> Tensor[1]    (current photos ID)

# --- Cell 27 ---
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

def get_object_detection_model(num_classes):
    # Load a model pre-trained on the COCO dataset
    # FIXED: Added the missing 'r' in fasterrcnn
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

    # Get the number of input features for the classification head
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # Replace the pre-trained box predictor head with a brand new one
    # We add 1 to accommodate the background class
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)

    return model

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model = get_object_detection_model(NUM_CLASSES)
model.to(device)

# --- Cell 28 ---
import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# 1. Initialize optimizer and history tracking structure

# Initialize optimizer and lr_scheduler (required before loading state_dict if resuming)
optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

NUM_EPOCHS = 10 # Set as needed (e.g., 10 or 20) - This is the total number of epochs to run
start_epoch = 0
best_val_loss = float('inf')

# Metrics history dictionary for future plotting
history = {
    "train_loss": [],
    "val_loss": []
}


USE_AMP = True        # Optional: Set to False to disable Mixed Precision Training
USE_LR_WARMUP = True  # Optional: Set to False to disable linear LR warmup

if USE_AMP:
    scaler = torch.cuda.amp.GradScaler()
else:
    scaler = None

if USE_LR_WARMUP:
    warmup_iters = min(1000, len(train_loader) - 1)
    lr_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, total_iters=warmup_iters)

# --- Check and load latest checkpoint ---
latest_checkpoint_epoch = -1
latest_checkpoint_path = None

if os.path.exists(checkpoint_dir): # checkpoint_dir is defined in an earlier cell
    for fname in os.listdir(checkpoint_dir):
        if fname.startswith('checkpoint_epoch_') and fname.endswith('.pth'):
            try:
                epoch_num = int(fname.split('_')[2].split('.')[0])
                if epoch_num > latest_checkpoint_epoch:
                    latest_checkpoint_epoch = epoch_num
                    latest_checkpoint_path = os.path.join(checkpoint_dir, fname)
            except (ValueError, IndexError):
                continue

if latest_checkpoint_path:
    print(f"--> Found latest checkpoint: {latest_checkpoint_path}. Resuming training...")
    checkpoint = torch.load(latest_checkpoint_path)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    # Check if lr_scheduler_state_dict exists in the checkpoint before loading
    if 'lr_scheduler_state_dict' in checkpoint:
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler_state_dict'])
    else:
        print("--> Warning: 'lr_scheduler_state_dict' not found in checkpoint. LR scheduler will be re-initialized.")

    start_epoch = checkpoint['epoch'] + 1
    history = checkpoint.get('history', history) # Load history if available, otherwise keep initialized
    best_val_loss = checkpoint.get('best_val_loss', float('inf')) # Load best_val_loss if available

    print(f"--> Successfully loaded! Training will resume from epoch {start_epoch}")
else:
    print("--> No checkpoint found. Training will start from scratch (epoch 0).")

for epoch in range(start_epoch, NUM_EPOCHS):
    print(f"\n--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")

    # === TRAIN STEP ===
    model.train()
    train_loss_epoch = 0.0
    for batch_idx, (images, targets) in enumerate(train_loader):
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        if USE_AMP:
            with torch.cuda.amp.autocast():
                loss_dict = model(images, targets)
        else:
            loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        if USE_AMP:
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.backward()
            optimizer.step()

        train_loss_epoch += losses.item()

        if USE_LR_WARMUP and epoch == 0:
            lr_warmup.step()


        # FIXED: Added intermediate print statement every 10 batches
        if batch_idx % 10 == 0:
            print(f"Epoch [{epoch + 1}/{NUM_EPOCHS}] Batch [{batch_idx}/{len(train_loader)}] Loss: {losses.item():.4f}")

    avg_train_loss = train_loss_epoch / len(train_loader)
    history["train_loss"].append(avg_train_loss)

    # === VALIDATION STEP ===
    # Note: We INTENTIONALLY leave the model in train() mode under torch.no_grad()
    # so that Faster R-CNN returns the loss dictionary instead of predictions.
    val_loss_epoch = 0.0
    with torch.no_grad():
        for images, targets in val_loader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict_val = model(images, targets)
            losses_val = sum(loss for loss in loss_dict_val.values())
            val_loss_epoch += losses_val.item()

    avg_val_loss = val_loss_epoch / len(val_loader)
    history["val_loss"].append(avg_val_loss)

    # Printed at the end of every epoch
    print(f"--- Epoch {epoch + 1} Complete | Average Loss: {avg_train_loss:.4f} ---")
    print(f"-> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    lr_scheduler.step()

    # Save the best model based on validation loss
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save({'model_state_dict': model.state_dict(), 'history': history}, os.path.join(checkpoint_dir, "faster_rcnn_best.pth"))
        print("  [✓] New best model saved!")

    # ---saving checkpoints---
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'lr_scheduler_state_dict': lr_scheduler.state_dict(), # Save LR scheduler state
        'history': history, # Save training history
        'best_val_loss': best_val_loss, # Save best validation loss
    }

    checkpoint_name = f'checkpoint_epoch_{epoch}.pth'
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)

    torch.save(checkpoint, checkpoint_path)
    print(f"--- {epoch}-th  epochs checkpoints saved successfully! ---")

# --- Cell 29 ---
import matplotlib.pyplot as plt

# Ensure history is available. It should be loaded from the checkpoint.
if 'history' in locals() and history:
    epochs_ran = len(history['train_loss'])
    epochs = range(1, epochs_ran + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_loss'], 'b-', label='Training loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation loss')
    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()
else:
    print("Training history not available. Please run the training cell first to generate history data.")

print(f"Training stopped after {epochs_ran} epochs.")

# --- Cell 30 ---


# --- Cell 31 ---
import torch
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


# --- Cell 32 ---
import matplotlib.pyplot as plt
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


# --- Cell 33 ---
import os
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


# --- Cell 34 ---
import torch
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


# --- Cell 35 ---
import torchvision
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


# --- Cell 36 ---
import os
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
    print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
    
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


