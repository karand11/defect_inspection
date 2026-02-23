import os
import csv

raw_dir = "data/raw_images"
output_csv = "data/annotations/labels.csv"

rows = []
for filename in os.listdir(raw_dir):
    if filename.endswith(".jpg"):
        if "Positive" in filename:
            label = "defect"
        else:
            label = "no_defect"
        rows.append([filename, label])

os.makedirs("data/annotations", exist_ok=True)

with open(output_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_name", "label"])
    writer.writerows(rows)

print(f"Done. {len(rows)} rows written.")