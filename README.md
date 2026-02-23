# 🏭 Industrial Defect Detection System

A production-ready binary image classifier that detects surface defects using 
PyTorch, ResNet18, MLflow, and Flask. Built as an end-to-end ML pipeline 
mirroring real industrial inspection systems.

---

## 🎯 Project Overview

This project simulates a real factory defect inspection pipeline:

- Detects **surface cracks** in images
- Classifies images as **Defect** or **No Defect**
- Achieves **99% accuracy** on 40,000 images
- Tracks experiments with **MLflow**
- Serves predictions via a **REST API**

---

## 🗂 Project Structure
```
defect_inspection/
│
├── data/
│   ├── raw_images/          ← all dataset images
│   └── annotations/
│       └── labels.csv       ← image_name, label
│
├── src/
│   ├── __init__.py
│   ├── dataset.py           ← PyTorch Dataset + transforms
│   ├── model.py             ← ResNet18 transfer learning
│   ├── train.py             ← training loop + MLflow tracking
│   ├── evaluate.py          ← metrics + confusion matrix
│   └── utils.py             ← dataset validation
│
├── experiments/
│   ├── model.pth            ← saved best model
│   └── confusion_matrix.png ← evaluation output
│
├── app.py                   ← Flask REST API
├── move_images.py           ← moves Kaggle images to raw_images
├── prepare_annotations.py   ← creates labels.csv
├── requirements.txt
└── README.md
```

---

## 📦 Dataset

**Surface Crack Detection** from Kaggle:
https://www.kaggle.com/datasets/arunrk7/surface-crack-detection

- 40,000 images total
- 20,000 Positive (crack/defect)
- 20,000 Negative (no crack/no defect)
- Perfectly balanced dataset

---

## ⚙️ Setup & Installation

### 1. Clone or download the project
```bash
cd C:\Users\your_name
git clone <your_repo_url>
cd defect_inspection
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Step 1 — Move images into project
Place the Kaggle `Positive` and `Negative` folders in the project root, then:
```bash
python move_images.py
```

### Step 2 — Create annotation CSV
```bash
python prepare_annotations.py
```

### Step 3 — Validate dataset
```bash
python -m src.utils
```

### Step 4 — Train the model
```bash
python -m src.train
```

### Step 5 — Evaluate the model
```bash
python -m src.evaluate
```

### Step 6 — Launch MLflow dashboard
```bash
mlflow ui
```
Open http://127.0.0.1:5000 in your browser.

### Step 7 — Start the API
```bash
python app.py
```

---

## 📊 Results

| Metric    | No Defect | Defect |
|-----------|-----------|--------|
| Precision | 0.99      | 0.99   |
| Recall    | 0.99      | 0.99   |
| F1 Score  | 0.99      | 0.99   |
| Accuracy  | **0.99**  |        |

---

## 🌐 API Usage

Start the server:
```bash
python app.py
```

**Endpoint:** `POST /predict`

**Request:** Send image as multipart form-data with key `image`

**Response:**
```json
{
  "prediction": "defect",
  "confidence": 97.43,
  "probabilities": {
    "no_defect": 2.57,
    "defect": 97.43
  }
}
```

---

## 🧠 ML Pipeline
```
Raw Images
    ↓
move_images.py
    ↓
Annotation CSV (prepare_annotations.py)
    ↓
Dataset Validation (utils.py)
    ↓
PyTorch Training with ResNet18 (train.py)
    ↓
MLflow Experiment Tracking
    ↓
Model Evaluation + Confusion Matrix (evaluate.py)
    ↓
Flask REST API (app.py)
```

---

## 🔧 Tech Stack

| Tool          | Purpose                    |
|---------------|----------------------------|
| PyTorch       | Model training             |
| ResNet18      | Transfer learning          |
| MLflow        | Experiment tracking        |
| Flask         | REST API deployment        |
| Pandas        | Data handling              |
| Scikit-learn  | Evaluation metrics         |
| Matplotlib    | Visualization              |
| Seaborn       | Confusion matrix plot      |

---

## 👤 Author

Karan  
Built as an end-to-end industrial ML pipeline project.

---

## 📄 License

MIT License






---

## 📚 What I Learned From This Project

### 1. Annotation Workflow
Learned how real ML pipelines start with raw data and how to create,
validate and manage annotation CSV files. Understood class imbalance
and how to check for missing files before training.

### 2. Python Project Structure
Moved away from notebooks and built a modular Python project with
separate files for dataset, model, training, evaluation and utilities.
This mirrors how real ML codebases are structured in industry.

### 3. Transfer Learning
Learned how to load a pretrained ResNet18 model, freeze its layers,
and replace only the final layer for a custom task. Understood why
industry uses pretrained models instead of training from scratch.

### 4. PyTorch Training Loop
Built a complete training loop from scratch including forward pass,
loss calculation, backpropagation, optimizer step, and learning rate
scheduling.

### 5. Data Augmentation
Applied real-world augmentations like random flips, brightness changes,
and normalization to simulate factory lighting variations and improve
model generalization.

### 6. Experiment Tracking with MLflow
Tracked hyperparameters like learning rate, batch size, and epochs
alongside metrics like train loss, train accuracy, and validation
accuracy across multiple runs. Understood why reproducibility matters
in ML.

### 7. Model Evaluation
Went beyond simple accuracy and learned to interpret precision, recall,
F1 score, and confusion matrix. Understood the difference between false
positives and false negatives in an industrial context.

### 8. REST API Deployment with Flask
Deployed the trained model as a REST API endpoint. Learned how to load
a saved model, accept image input, run inference, and return structured
JSON predictions. This simulates real production integration.

### 9. End to End Thinking
Most importantly, learned to think about the full pipeline from raw
images all the way to a deployed API rather than just focusing on
model accuracy. This is the industrial mindset that separates a data
scientist from an ML engineer.

---

> "I didn't just train a model. I built a system."