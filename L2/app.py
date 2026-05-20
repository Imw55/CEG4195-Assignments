import torch
import os
import numpy as np
from PIL import Image
import segmentation_models_pytorch as smp
from dotenv import load_dotenv

# -----------------------
# LOAD ENV
# -----------------------
load_dotenv()

INPUT_DIR = os.getenv("INPUT_DIR")
OUTPUT_DIR = os.getenv("OUTPUT_DIR")
MODEL_PATH = os.getenv("MODEL_PATH")
IMG_SIZE = int(os.getenv("IMG_SIZE", 500))
DEVICE = os.getenv("DEVICE", "cpu")
THRESHOLD = float(os.getenv("THRESHOLD", 0.5))

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------
# LOAD MODEL
# -----------------------
def load_model():
    device = DEVICE if torch.cuda.is_available() else "cpu"

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    print("Model loaded")
    return model, device


model, device = load_model()

# -----------------------
# INFERENCE LOOP
# -----------------------
def run_inference():
    files = os.listdir(INPUT_DIR)

    if len(files) == 0:
        print("No input images found")
        return

    for file in files:
        if not file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img_path = os.path.join(INPUT_DIR, file)

        # Load image
        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))

        x = np.array(img).astype(np.float32) / 255.0
        x = np.transpose(x, (2, 0, 1))
        x = torch.from_numpy(x).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            out = model(x)
            out = torch.sigmoid(out)

        mask = out.squeeze().cpu().numpy()
        mask = (mask > THRESHOLD).astype(np.uint8) * 255

        name = os.path.splitext(file)[0]
        save_path = os.path.join(OUTPUT_DIR, f"{name}_mask.png")

        Image.fromarray(mask).save(save_path)

        print(f"Saved: {save_path}")

    print("Inference complete")


if __name__ == "__main__":
    run_inference()