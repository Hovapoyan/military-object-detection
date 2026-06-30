import json
import os

notebook_path = r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\Military_DLproject_1.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb.get("cells", []):
    src = cell.get("source", [])
    if not isinstance(src, list):
        continue
    src_str = "".join(src)

    # Replace model initialization (add anchor generator)
    if "def get_object_detection_model(num_classes):" in src_str:
        old_model_func = """def get_object_detection_model(num_classes):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # num_classes + 1 for background
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model"""
        
        new_model_func = """from torchvision.models.detection.anchor_utils import AnchorGenerator
def get_object_detection_model(num_classes):
    # Custom Anchor Generator for tiny UAV objects
    anchor_generator = AnchorGenerator(sizes=((8,), (16,), (32,), (64,), (128,)), aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT", rpn_anchor_generator=anchor_generator)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # num_classes + 1 for background
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model"""
        
        # Also need to replace the version in cell 49 if it exists
        old_model_func_2 = """def get_object_detection_model(num_classes):
    # Load a model pre-trained on the COCO dataset
    # FIXED: Added the missing 'r' in fasterrcnn
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")

    # Get the number of input features for the classification head
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # Replace the pre-trained box predictor head with a brand new one
    # We add 1 to accommodate the background class
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)

    return model"""
        
        src_str = src_str.replace(old_model_func, new_model_func)
        src_str = src_str.replace(old_model_func_2, new_model_func)

    # Replace training loop parameters
    if "NUM_EPOCHS = 10" in src_str and "lr_scheduler" in src_str:
        src_str = src_str.replace("NUM_EPOCHS = 10", "NUM_EPOCHS = 30")
        src_str = src_str.replace("lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)", "lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)")
        src_str = src_str.replace("best_val_loss = float('inf')", "best_map = 0.0")
        src_str = src_str.replace("history = {\"train_loss\": [], \"val_loss\": []}", "history = {\"train_loss\": [], \"val_map\": []}")
        src_str = src_str.replace("best_val_loss = checkpoint.get('best_val_loss', float('inf'))", "best_map = checkpoint.get('best_map', 0.0)")

        # Validation step replacement
        old_val_step = """    val_loss_epoch = 0.0
    with torch.no_grad():
        for images, targets in val_loader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict_val = model(images, targets)
            losses_val = sum(loss for loss in loss_dict_val.values())
            val_loss_epoch += losses_val.item()

    avg_val_loss = val_loss_epoch / len(val_loader)
    history["val_loss"].append(avg_val_loss)

    print(f"--- Epoch {epoch + 1} Complete | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} ---")
    lr_scheduler.step()

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss"""

        new_val_step = """    # Validation step using mAP
    model.eval() # Switch to evaluation mode for metric calculation
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
    metric = MeanAveragePrecision().to(device)
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            preds = model(images)
            metric.update(preds, targets)
            
    results = metric.compute()
    avg_val_map = results['map'].item()
    history["val_map"] = history.get("val_map", [])
    history["val_map"].append(avg_val_map)

    print(f"--- Epoch {epoch + 1} Complete | Train Loss: {avg_train_loss:.4f} | Val mAP: {avg_val_map:.4f} ---")
    lr_scheduler.step()

    if avg_val_map > best_map:
        best_map = avg_val_map"""
        
        src_str = src_str.replace(old_val_step, new_val_step)
        
        # Also fix the checkpoint save
        src_str = src_str.replace("'best_val_loss': best_val_loss", "'best_map': best_map")

    cell["source"] = src_str.splitlines(keepends=True)

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Applied architecture and training loop fixes successfully.")
