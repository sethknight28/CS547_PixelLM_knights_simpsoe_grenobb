import json
from pathlib import Path
from PIL import Image

with open("MMR dataset/MMR_val.json", "r") as f:
    data = json.load(f)

root = Path("dataset/refer_seg/images/mscoco/images")

missing = []
invalid = []

for record in data:
    path = root / record["file_name"]

    if not path.exists():
        missing.append(str(path))
        continue

    try:
        with Image.open(path) as img:
            img.verify()
    except Exception:
        invalid.append(str(path))

print("Total records:", len(data))
print("Missing images:", len(missing))
print("Invalid images:", len(invalid))