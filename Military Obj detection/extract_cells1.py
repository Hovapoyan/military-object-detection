import json

notebook_path = r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\Military_DLproject_1.ipynb"
with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

with open(r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\notebook1_cells.py", "w", encoding="utf-8") as out:
    for i, cell in enumerate(nb.get("cells", [])):
        cell_type = cell.get("cell_type", "unknown")
        out.write(f"\n# ==========================================\n")
        out.write(f"# CELL {i} ({cell_type})\n")
        out.write(f"# ==========================================\n")
        source = cell.get("source", [])
        if isinstance(source, list):
            source = "".join(source)
        out.write(source)
        out.write("\n")
