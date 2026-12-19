"""Generate the small synthetic image datasets in examples/ (deterministic).

  shapes_cls.zip  image classification: circle/ square/ triangle/ (24 images each, 64x64)
  shapes_vlm.zip  vision-language: data.jsonl + images/, "What shape is this and what colour?"

Run:  uv run python examples/_make_vision_examples.py
"""

from __future__ import annotations

import io
import json
import random
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
COLORS = {"red": (220, 40, 40), "green": (40, 170, 70), "blue": (40, 90, 220), "orange": (240, 150, 30)}
SHAPES = ["circle", "square", "triangle"]


def draw(shape: str, color: tuple[int, int, int], rng: random.Random, size: int = 64) -> Image.Image:
    bg = tuple(rng.randint(225, 255) for _ in range(3))
    im = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(im)
    r = rng.randint(size // 5, size // 3)
    cx, cy = rng.randint(r + 2, size - r - 2), rng.randint(r + 2, size - r - 2)
    if shape == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
    elif shape == "square":
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
    else:
        d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)
    return im


def png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def make_cls(path: Path, per_class: int = 24, seed: int = 0) -> None:
    rng = random.Random(seed)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for shape in SHAPES:
            for i in range(per_class):
                color = rng.choice(list(COLORS.values()))
                z.writestr(f"shapes/{shape}/{shape}_{i:03d}.png", png(draw(shape, color, rng)))


def make_vlm(path: Path, n: int = 36, seed: int = 1) -> None:
    rng = random.Random(seed)
    rows = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(n):
            shape, (cname, color) = rng.choice(SHAPES), rng.choice(list(COLORS.items()))
            name = f"images/{i:03d}.png"
            z.writestr(name, png(draw(shape, color, rng)))
            rows.append({"image": name, "prompt": "What shape is this and what colour is it?",
                         "response": f"A {cname} {shape}."})
        z.writestr("data.jsonl", "\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    make_cls(HERE / "shapes_cls.zip")
    make_vlm(HERE / "shapes_vlm.zip")
    print("wrote shapes_cls.zip and shapes_vlm.zip")
