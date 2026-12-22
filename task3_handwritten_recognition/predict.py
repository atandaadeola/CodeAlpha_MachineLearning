"""Predict the digit in a photo of your handwriting.
Usage: python predict.py my_handwriting/5.jpeg"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from skimage.filters import threshold_otsu

HERE = Path(__file__).parent


def prepare(path):
    """Turn a photo (dark ink, white paper) into an MNIST-style 28x28 image."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    img.thumbnail((600, 600))
    a = 255 - np.array(img, dtype=float)          # ink becomes bright
    a = ndimage.gaussian_filter(a, 1)
    mask = a > threshold_otsu(a)
    labels, n = ndimage.label(mask)
    if n == 0:
        raise ValueError("No writing found in the photo")
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    mask = np.isin(labels, np.where(sizes > 0.1 * sizes.max())[0] + 1)   # drop specks
    rows, cols = np.where(mask)
    crop = (a * mask)[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    crop = Image.fromarray((crop / crop.max() * 255).astype(np.uint8))
    scale = 20 / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))
    out = np.array(canvas, dtype=float)
    cy, cx = ndimage.center_of_mass(out)
    return ndimage.shift(out, (13.5 - cy, 13.5 - cx), order=1) / 255.0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python predict.py <photo>")
    from tensorflow import keras
    model = keras.models.load_model(HERE / "digit_model.keras")
    probs = model.predict(prepare(sys.argv[1])[None, ..., None], verbose=0)[0]
    print(f"Predicted digit: {probs.argmax()} (confidence {probs.max():.1%})")
