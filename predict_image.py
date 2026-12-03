import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = (
    ROOT / "yearbook_work" / "checkpoints" / "own_cnn_tune_lr7e-4_e10.pt"
)
MODEL_SOURCE = ROOT / "notebook_src" / "06_model.py"
YEAR_MIN = 1905
YEAR_SPAN = 108
IMAGE_SIZE = 64


def load_model_class():
    spec = importlib.util.spec_from_file_location("yearbook_model_definition", MODEL_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError("Could not load model definition from " + str(MODEL_SOURCE))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.YearbookCNN


def preprocess_image(image_path):
    with Image.open(image_path) as image:
        grayscale = image.convert("L")
        resized = grayscale.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    return (tensor - 0.5) / 0.5


def main():
    parser = argparse.ArgumentParser(
        description="Predict a year from one portrait with the selected Yearbook CNN."
    )
    parser.add_argument("image", type=Path, help="Path to a portrait image")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Model checkpoint (default: validation-selected final CNN)",
    )
    args = parser.parse_args()
    image_path = args.image.expanduser().resolve()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    if not image_path.is_file():
        parser.error("image file not found: " + str(image_path))
    if not checkpoint_path.is_file():
        parser.error("checkpoint file not found: " + str(checkpoint_path))

    model_class = load_model_class()
    model = model_class()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "state_dict" not in checkpoint:
        raise ValueError("checkpoint does not contain a state_dict: " + str(checkpoint_path))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    input_tensor = preprocess_image(image_path)
    with torch.inference_mode():
        prediction_unit = float(model(input_tensor).item())
    prediction_year = prediction_unit * YEAR_SPAN + YEAR_MIN
    print("Predicted year: %.1f" % prediction_year)
    print(
        "Input was converted to 64x64 grayscale and normalized to [-1, 1]; "
        "this is a regression estimate, not a confidence score."
    )


if __name__ == "__main__":
    main()
