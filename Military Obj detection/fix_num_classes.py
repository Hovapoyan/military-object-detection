import json
import os

notebook_path = r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\Military_DLproject_1.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb.get("cells", []):
    src = cell.get("source", [])
    if not isinstance(src, list):
        src = [src]
        
    new_src = []
    for line in src:
        # Check for assignment to NUM_CLASSES
        if "NUM_CLASSES" in line and "=" in line and "6" in line:
            # Safely replace NUM_CLASSES = 6 with NUM_CLASSES = 5
            line = line.replace("NUM_CLASSES = 6", "NUM_CLASSES = 5")
            line = line.replace("NUM_CLASSES=6", "NUM_CLASSES=5")
        new_src.append(line)
    
    cell["source"] = new_src

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Updated NUM_CLASSES to 5 in Military_DLproject_1.ipynb")
