import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader

from src.dataset import DefectDataset, get_transforms
from src.model import get_model

MODEL_PATH = "experiments/model.pth"
CSV_PATH   = "data/annotations/labels.csv"
IMAGE_DIR  = "data/raw_images"


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_model(num_classes=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    dataset = DefectDataset(CSV_PATH, IMAGE_DIR, transform=get_transforms("val"))
    loader  = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            outputs = model(imgs)
            preds   = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # Classification Report
    print("=== Classification Report ===")
    print(classification_report(
        all_labels, all_preds,
        target_names=["no_defect", "defect"]
    ))

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=["no_defect", "defect"],
        yticklabels=["no_defect", "defect"],
        cmap="Blues"
    )
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("experiments/confusion_matrix.png")
    plt.show()
    print("Confusion matrix saved to experiments/confusion_matrix.png")


if __name__ == "__main__":
    evaluate()