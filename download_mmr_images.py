
import json
import os
import subprocess
from pathlib import Path

JSON_PATH = "MMR dataset/MMR_val.json"
OUTPUT_DIR = Path("dataset/refer_seg/images/mscoco/images")

with open(JSON_PATH, "r") as f:
    data = json.load(f)

total = len(data)
downloaded = 0
skipped = 0
failed = []

for index, record in enumerate(data, start=1):
    relative_path = record["file_name"]
    image_path = OUTPUT_DIR / relative_path

    if image_path.exists() and image_path.stat().st_size > 0:
        skipped += 1
        continue

    image_path.parent.mkdir(parents=True, exist_ok=True)

    url = record["coco_url"].replace("https://", "http://")

    result = subprocess.run(
        ["wget", "-q", "-O", str(image_path), url],
        capture_output=True
    )

    if result.returncode == 0 and image_path.exists() and image_path.stat().st_size > 0:
        downloaded += 1
    else:
        failed.append(relative_path)
        if image_path.exists():
            image_path.unlink()

    if index % 100 == 0 or index == total:
        print(
            f"Progress: {index}/{total} | "
            f"Downloaded: {downloaded} | "
            f"Skipped: {skipped} | "
            f"Failed: {len(failed)}"
        )

print("\nDownload complete!")
print("Downloaded:", downloaded)
print("Already existed:", skipped)
print("Failed:", len(failed))

if failed:
    print("\nFailed image paths:")
    for path in failed:
        print(path)
