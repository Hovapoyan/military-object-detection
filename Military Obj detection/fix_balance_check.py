import json

notebook_path = r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\Military_DLproject.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cells = nb.get("cells", [])

# Find where df_train_remapped is used and insert the balance check right after it
insert_idx = -1
for i, cell in enumerate(cells):
    src = "".join(cell.get("source", []))
    if "df_train_remapped, categories_dict_remapped, coco_train_remapped = load_annotations_df" in src:
        insert_idx = i + 1

if insert_idx != -1:
    cells.insert(insert_idx, {
        "cell_type": "markdown",
        "metadata": {},
        "source": ["### Class Balance Check\n", "Let's check the distribution of the 5 remaining classes to see if any are rare."]
    })
    cells.insert(insert_idx + 1, {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": ["# Print exact counts per class\n", "print(df_train_remapped['category_id'].value_counts().sort_index())"]
    })
    
    nb["cells"] = cells
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("Class balance check successfully inserted.")
else:
    print("Could not find insertion point for class balance check.")
