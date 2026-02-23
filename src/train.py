import torch
import mlflow
import mlflow.pytorch
from torch.utils.data import DataLoader, random_split
from torchvision.models import resnet18, ResNet18_Weights

from src.dataset import DefectDataset, get_transforms
from src.model import get_model

# ─── Config ───────────────────────────────────────────────
CSV_PATH    = "data/annotations/labels.csv"
IMAGE_DIR   = "data/raw_images"
EPOCHS      = 3
BATCH_SIZE  = 64
LR          = 0.001
VAL_SPLIT   = 0.2
SAVE_PATH   = "experiments/model.pth"
MAX_TRAIN   = 3000    # use only 3000 images for training
MAX_VAL     = 500     # use only 500 images for validation
# ──────────────────────────────────────────────────────────


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset
    full_dataset = DefectDataset(CSV_PATH, IMAGE_DIR, transform=get_transforms("train"))
    val_dataset  = DefectDataset(CSV_PATH, IMAGE_DIR, transform=get_transforms("val"))

    total      = len(full_dataset)
    val_size   = int(total * VAL_SPLIT)
    train_size = total - val_size

    train_set, _ = random_split(full_dataset, [train_size, val_size])
    _, val_set   = random_split(val_dataset,  [train_size, val_size])

    # Limit dataset size for faster training on CPU
    train_size = min(train_size, MAX_TRAIN)
    val_size   = min(val_size,   MAX_VAL)

    train_set, _ = random_split(train_set, [train_size, len(train_set) - train_size])
    val_set,   _ = random_split(val_set,   [val_size,   len(val_set)   - val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Training on {train_size} images, validating on {val_size} images")

    # Model (updated to avoid deprecation warning)
    model = get_model(num_classes=2).to(device)

    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LR)
    criterion = torch.nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    # MLflow tracking
    mlflow.set_experiment("defect_inspection")

    with mlflow.start_run():
        mlflow.log_param("epochs",       EPOCHS)
        mlflow.log_param("batch_size",   BATCH_SIZE)
        mlflow.log_param("lr",           LR)
        mlflow.log_param("model",        "resnet18")
        mlflow.log_param("train_size",   train_size)
        mlflow.log_param("val_size",     val_size)

        best_val_acc = 0.0

        for epoch in range(EPOCHS):

            # ── Training ──
            model.train()
            running_loss = 0.0
            correct      = 0

            for batch_idx, (imgs, labels) in enumerate(train_loader):
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss    = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                preds         = torch.argmax(outputs, dim=1)
                correct      += (preds == labels).sum().item()

                # Print progress every 10 batches
                if (batch_idx + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | "
                          f"Loss: {loss.item():.4f}")

            train_loss = running_loss / len(train_loader)
            train_acc  = correct / train_size

            # ── Validation ──
            model.eval()
            val_correct = 0

            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    outputs      = model(imgs)
                    preds        = torch.argmax(outputs, dim=1)
                    val_correct += (preds == labels).sum().item()

            val_acc = val_correct / val_size

            print(f"\nEpoch [{epoch+1}/{EPOCHS}] "
                  f"Loss: {train_loss:.4f}  "
                  f"Train Acc: {train_acc:.4f}  "
                  f"Val Acc: {val_acc:.4f}\n")

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc",  train_acc,  step=epoch)
            mlflow.log_metric("val_acc",    val_acc,    step=epoch)

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), SAVE_PATH)
                print(f"  ✅ Best model saved (val_acc={val_acc:.4f})\n")

            scheduler.step()

        mlflow.log_metric("best_val_acc", best_val_acc)
        print(f"Training complete. Best Val Acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    train()