import json
import os

notebook_path = r"c:\Users\Anahi\OneDrive\Desktop\Military Obj detection\Military_DLproject.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb.get("cells", []):
    src = cell.get("source", [])
    if isinstance(src, list):
        src_str = "".join(src)
    else:
        src_str = src
        
    if "api_key=os.environ.get(\"ROBOFLOW_API_KEY\", \"YOUR_KEY_HERE\") # TODO: Insert your API key here)" in src_str:
        # The trailing parenthesis was accidentally commented out
        new_src = src_str.replace(
            "api_key=os.environ.get(\"ROBOFLOW_API_KEY\", \"YOUR_KEY_HERE\") # TODO: Insert your API key here)",
            "api_key=os.environ.get(\"ROBOFLOW_API_KEY\", \"YOUR_KEY_HERE\")) # TODO: Insert your API key here"
        )
        cell["source"] = new_src.splitlines(keepends=True)
        
with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Fixed syntax error in Roboflow cell.")
