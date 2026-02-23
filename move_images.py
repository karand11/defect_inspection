import os
import shutil

# ─── Set these paths to where you extracted the Kaggle dataset ───
POSITIVE_DIR = "Positive"   # folder with crack images
NEGATIVE_DIR = "Negative"   # folder with no-crack images
OUTPUT_DIR   = "data/raw_images"
# ─────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

def copy_images(source_dir, prefix, output_dir):
    files = [f for f in os.listdir(source_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    print(f"Found {len(files)} images in {source_dir}")

    for i, filename in enumerate(files):
        ext         = os.path.splitext(filename)[1]
        new_name    = f"{prefix}_{i:05d}{ext}"   # e.g. Positive_00001.jpg
        src_path    = os.path.join(source_dir, filename)
        dest_path   = os.path.join(output_dir, new_name)
        shutil.copy2(src_path, dest_path)

    print(f"Copied {len(files)} files with prefix '{prefix}'")
    return len(files)

pos_count = copy_images(POSITIVE_DIR, "Positive", OUTPUT_DIR)
neg_count = copy_images(NEGATIVE_DIR, "Negative", OUTPUT_DIR)

print(f"\nDone!")
print(f"Total images in {OUTPUT_DIR}: {pos_count + neg_count}")
print(f"  Positive (defect):    {pos_count}")
print(f"  Negative (no_defect): {neg_count}")
