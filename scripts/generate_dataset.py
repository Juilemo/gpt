"""Generate a small synthetic dataset for image-processing demos."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"


def make_background(size: int) -> Image.Image:
    base = Image.new("RGB", (size, size), color=(20, 20, 30))
    grad = np.linspace(0, 80, size, dtype=np.uint8)
    gradient = np.repeat(grad[np.newaxis, :], size, axis=0)
    gradient_img = Image.fromarray(gradient, mode="L").convert("RGB")
    return Image.blend(base, gradient_img, alpha=0.5)


def draw_shapes(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    draw = ImageDraw.Draw(image)
    size = image.size[0]

    for _ in range(5):
        x0, y0 = rng.integers(0, size // 2, size=2)
        x1, y1 = rng.integers(size // 2, size, size=2)
        color = tuple(int(x) for x in rng.integers(80, 255, size=3))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=int(size * 0.02))

    for _ in range(8):
        x, y = rng.integers(0, size, size=2)
        radius = int(rng.integers(size * 0.05, size * 0.15))
        bbox = [x - radius, y - radius, x + radius, y + radius]
        color = tuple(int(x) for x in rng.integers(40, 200, size=3))
        draw.ellipse(bbox, fill=color, outline=(255, 255, 255), width=int(size * 0.01))

    return image


def add_texture(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    noise = rng.normal(0, 12, size=(image.size[1], image.size[0], 3)).astype(np.int16)
    noisy = np.clip(np.array(image, dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    textured = Image.fromarray(noisy, mode="RGB")
    return textured.filter(ImageFilter.GaussianBlur(radius=1.2))


def generate_sample(name: str, size: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    image = make_background(size)
    image = draw_shapes(image, rng)
    image = add_texture(image, rng)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.png"
    image.save(path)
    print(f"Saved {path.relative_to(ROOT)}")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    samples = [
        ("city_blocks", 256, 42),
        ("concentric", 256, 7),
        ("rings", 256, 99),
        ("targets", 256, 314),
    ]

    for name, size, seed in samples:
        generate_sample(name, size, seed)

    print("Synthetic dataset ready in data/raw")


if __name__ == "__main__":
    main()
