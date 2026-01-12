"""End-to-end digital image processing example with a tiny dataset."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


@dataclass
class ImagePipelineResult:
    name: str
    grayscale: Image.Image
    equalized: Image.Image
    blurred: Image.Image
    edges: Image.Image
    thresholded: Image.Image


# --- Utility functions ----------------------------------------------------


def load_images(paths: Iterable[Path]) -> List[tuple[str, Image.Image]]:
    images = []
    for path in paths:
        with Image.open(path) as img:
            images.append((path.stem, img.convert("RGB")))
    return images


def to_grayscale(image: Image.Image) -> Image.Image:
    return ImageOps.grayscale(image)


def equalize_histogram(image: Image.Image) -> Image.Image:
    return ImageOps.equalize(image)


def gaussian_blur(image: Image.Image, radius: float = 1.4) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def sobel_edges(image: Image.Image) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32)
    arr = arr / 255.0

    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)

    gx = convolve(arr, kx)
    gy = convolve(arr, ky)
    mag = np.sqrt(gx**2 + gy**2)
    mag = np.clip(mag * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(mag, mode="L")


def simple_threshold(image: Image.Image, *, threshold: int = 80) -> Image.Image:
    arr = np.asarray(image, dtype=np.uint8)
    mask = (arr > threshold).astype(np.uint8) * 255
    return Image.fromarray(mask, mode="L")


def convolve(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve a grayscale array with a 3x3 kernel using padding."""
    padded = np.pad(arr, 1, mode="edge")
    output = np.zeros_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            region = padded[i : i + 3, j : j + 3]
            output[i, j] = float(np.sum(region * kernel))
    return output


# --- Pipeline ------------------------------------------------------------


def process_image(name: str, image: Image.Image) -> ImagePipelineResult:
    grayscale = to_grayscale(image)
    equalized = equalize_histogram(grayscale)
    blurred = gaussian_blur(equalized)
    edges = sobel_edges(blurred)
    thresholded = simple_threshold(edges)
    return ImagePipelineResult(name, grayscale, equalized, blurred, edges, thresholded)


def save_pipeline_outputs(result: ImagePipelineResult) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    steps = [
        ("grayscale", result.grayscale),
        ("equalized", result.equalized),
        ("blurred", result.blurred),
        ("edges", result.edges),
        ("mask", result.thresholded),
    ]

    for suffix, image in steps:
        out_path = PROCESSED_DIR / f"{result.name}_{suffix}.png"
        image.save(out_path)
        print(f"Saved {out_path.relative_to(ROOT)}")

    plot_path = PROCESSED_DIR / f"{result.name}_pipeline.png"
    save_overview_plot(result, plot_path)
    print(f"Saved {plot_path.relative_to(ROOT)}")


def save_overview_plot(result: ImagePipelineResult, path: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(14, 3))
    images = [
        (result.grayscale, "Grayscale"),
        (result.equalized, "Histogram EQ"),
        (result.blurred, "Gaussian Blur"),
        (result.edges, "Sobel Edges"),
        (result.thresholded, "Binary Mask"),
    ]

    for ax, (img, title) in zip(axes, images):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_pipeline():
    if not RAW_DIR.exists():
        raise SystemExit(
            "Dataset not found. Run `python scripts/generate_dataset.py` first to create data/raw images."
        )

    images = load_images(sorted(RAW_DIR.glob("*.png")))
    if not images:
        raise SystemExit(
            "No images present. Run `python scripts/generate_dataset.py` to create synthetic samples."
        )

    for name, image in images:
        result = process_image(name, image)
        save_pipeline_outputs(result)

    print("Processing complete. Check data/processed for outputs.")


if __name__ == "__main__":
    run_pipeline()
