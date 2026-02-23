import io
import torch
from flask import Flask, request, jsonify
from PIL import Image

from src.model import get_model
from src.dataset import get_transforms

app = Flask(__name__)

# Load model once at startup
MODEL_PATH = "experiments/model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = get_model(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

transform = get_transforms("val")
LABELS = {0: "no_defect", 1: "defect"}


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Defect Detection API is running."})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded. Send image as form-data with key 'image'"}), 400

    file = request.files["image"]

    try:
        img    = Image.open(io.BytesIO(file.read())).convert("RGB")
        tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            output      = model(tensor)
            probabilities = torch.softmax(output, dim=1).squeeze().tolist()
            pred_class  = torch.argmax(output, dim=1).item()

        return jsonify({
            "prediction":    LABELS[pred_class],
            "confidence":    round(probabilities[pred_class] * 100, 2),
            "probabilities": {
                "no_defect": round(probabilities[0] * 100, 2),
                "defect":    round(probabilities[1] * 100, 2)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
