"""Slide assets for the CS156 lightning talk: the idea of activation interpretation.

Produces a single illustrative overlay for the cat classifier plus the four
reference photos. No metrics, no evaluation - the slide only shows the idea.

Run with assignment-2-submission/.venv/bin/python.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

SUB = Path(__file__).resolve().parent.parent / "assignment-2-submission"
sys.path.insert(0, str(SUB / "pi-experiment"))
from backbones import DEVICE  # noqa: E402
from common import load_split, reference_paths  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets"
OUT.mkdir(exist_ok=True)

RESNET_CACHE = SUB / "pi-experiment" / "cache" / "resnet50_avg_98_56e4f3e3102b9592.npz"
EXAMPLE_CROP = "img_0042_cat1.jpg"
REFERENCE_PX = 900
VIEW_SIZE = 224
RESIZE_SIDE = 256
PROBE_C = 1.0
OVERLAY_ALPHA = 0.45


def load_resnet():
    """ResNet50 trunk up to layer4, plus the pooling head and input transform."""
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights).eval().to(DEVICE)
    conv = torch.nn.Sequential(*list(model.children())[:-2]).eval()
    pool = torch.nn.Sequential(*list(model.children())[-2:-1]).eval()
    return conv, pool, weights.transforms()


def feature_map(conv, transform, image):
    with torch.no_grad():
        return conv(transform(image.convert("RGB")).unsqueeze(0).to(DEVICE))


def cam_from_probe(activations, weights):
    """Class activation map: the probe's weights applied to the last conv features."""
    cam = torch.relu(torch.einsum("k,nkhw->nhw", weights, activations))[0]
    cam = cam.cpu().numpy()
    cam = np.asarray(Image.fromarray(cam).resize((VIEW_SIZE, VIEW_SIZE), Image.BILINEAR))
    return cam / max(cam.max(), 1e-8)


def view_box(width, height):
    """Region of the original image that survives resize(256) + centre crop(224)."""
    scale = RESIZE_SIDE / min(width, height)
    side = VIEW_SIZE / scale
    return (width - side) / 2, (height - side) / 2, side


def main():
    split = load_split()
    paths, y = split["paths"], split["y"]
    train_idx = split["train_idx"]
    crop_path = next(p for p in paths if p.name == EXAMPLE_CROP)
    true_class = int(y[[p.name for p in paths].index(EXAMPLE_CROP)])

    conv, pool, transform = load_resnet()
    cached = normalize(np.load(RESNET_CACHE)["x"])
    probe = LogisticRegression(max_iter=5000, C=PROBE_C).fit(cached[train_idx], y[train_idx])

    image = Image.open(crop_path)
    activations = feature_map(conv, transform, image)
    weights = torch.tensor(probe.coef_[true_class], dtype=torch.float32).to(DEVICE)
    cam = gaussian_filter(cam_from_probe(activations, weights), sigma=2.0)

    left, top, side = view_box(*image.size)
    fig, ax = plt.subplots(figsize=(5.0, 5.0 * image.size[1] / image.size[0]), dpi=220)
    ax.imshow(image.convert("RGB"))
    rgba = plt.cm.jet(cam)
    rgba[..., 3] = np.clip(cam ** 0.7, 0, 1) * OVERLAY_ALPHA / 0.45 * 0.62
    ax.imshow(rgba, extent=(left, left + side, top + side, top), interpolation="bilinear")
    ax.set_xlim(0, image.size[0])
    ax.set_ylim(image.size[1], 0)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(OUT / "idea.png", transparent=True)
    plt.close(fig)

    for index, source in enumerate(reference_paths()):
        photo = Image.open(source).convert("RGB")
        photo.thumbnail((REFERENCE_PX, REFERENCE_PX))
        photo.save(OUT / f"cat{index + 1}.jpg", quality=92)

    print(f"overlay: {crop_path.name}, Cat {true_class + 1}, peak at {np.unravel_index(cam.argmax(), cam.shape)}")


if __name__ == "__main__":
    main()
