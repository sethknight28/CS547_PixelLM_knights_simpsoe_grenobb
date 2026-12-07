
import json
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

# Dataset paths
json_path = "MMR dataset/MMR_val.json"
image_dir = "dataset/refer_seg/images/mscoco/images"
output_path = "mmr_gt_overlay.png"

# Select an example
record_index = 7
answer_index = 0

# Load MMR validation data
with open(json_path, "r") as f:
    data = json.load(f)

record = data[record_index]
answer = record["answers"][answer_index][0]

# Load the original color image
image_path = f"{image_dir}/{record['file_name']}"
image = Image.open(image_path).convert("RGB")
image_array = np.array(image).copy()

# Decode the ground-truth segmentation mask
mask = mask_utils.decode(answer["segmentation"])

# Handle multiple masks, if present
if mask.ndim == 3:
    mask = np.any(mask, axis=2)

mask = mask.astype(bool)

# Resize only if the mask and image dimensions differ
if mask.shape != image_array.shape[:2]:
    mask_image = Image.fromarray(mask.astype(np.uint8) * 255)
    mask_image = mask_image.resize(
        image.size, Image.Resampling.NEAREST
    )
    mask = np.array(mask_image) > 0

# Apply a semi-transparent red overlay
overlay = image_array.astype(np.float32)
red = np.array([255, 0, 0], dtype=np.float32)
alpha = 0.45

overlay[mask] = (
    (1 - alpha) * overlay[mask] + alpha * red
).astype(np.uint8)

# Save the result
overlay = np.clip(overlay, 0, 255).astype(np.uint8)
Image.fromarray(overlay).save(output_path)

print("Question:", record["questions"][0])
print("Image:", record["file_name"])
print("Saved overlay:", output_path)
