import json
import requests
from pathlib import Path

JSON_PATH = "MMR dataset/MMR_val.json"
OUTPUT_DIR = Path("dataset/refer_seg/images/mscoco/images")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

total = len(data)
downloaded = 0
skipped = 0
failed = []

session = requests.Session()

for index, record in enumerate(data, start=1):
    relative_path = record["file_name"]
    image_path = OUTPUT_DIR / relative_path

    # Skip images that have already been downloaded
    if image_path.exists() and image_path.stat().st_size > 0:
        skipped += 1
        continue

    image_path.parent.mkdir(parents=True, exist_ok=True)

    url = record["coco_url"]

    try:
        response = session.get(url, timeout=30)
        response.raise_for_status()

        # Save image
        image_path.write_bytes(response.content)

        # Verify downloaded file
        if image_path.exists() and image_path.stat().st_size > 0:
            downloaded += 1
        else:
            failed.append(relative_path)

    except requests.RequestException as e:
        failed.append(relative_path)
        print(f"\nFailed: {relative_path} | {e}")

    except OSError as e:
        failed.append(relative_path)
        print(f"\nFile error: {relative_path} | {e}")

    if index % 100 == 0 or index == total:
        print(
            f"Progress: {index}/{total} | "
            f"Downloaded: {downloaded} | "
            f"Skipped: {skipped} | "
            f"Failed: {len(failed)}"
        )

session.close()

print("\nDownload complete!")
print("Downloaded:", downloaded)
print("Already existed:", skipped)
print("Failed:", len(failed))

if failed:
    print("\nFailed image paths:")
    for path in failed:
        print(path)
