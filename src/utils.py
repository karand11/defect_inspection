import pandas as pd
import os

def validate_dataset(csv_path, image_dir):
    df = pd.read_csv(csv_path)

    print("=== Checking for missing image files ===")
    missing = []
    for filename in df["image_name"]:
        full_path = os.path.join(image_dir, filename)
        if not os.path.exists(full_path):
            missing.append(filename)

    if missing:
        print(f"WARNING: {len(missing)} files missing!")
        for f in missing:
            print(f"  - {f}")
    else:
        print("All files found.")

    print("\n=== Class Distribution ===")
    print(df["label"].value_counts())

    total = len(df)
    defect_count = (df["label"] == "defect").sum()
    no_defect_count = (df["label"] == "no_defect").sum()
    print(f"\nTotal samples: {total}")
    print(f"Defect: {defect_count} ({100*defect_count/total:.1f}%)")
    print(f"No Defect: {no_defect_count} ({100*no_defect_count/total:.1f}%)")

    return df


if __name__ == "__main__":
    validate_dataset("data/annotations/labels.csv", "data/raw_images")