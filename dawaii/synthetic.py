"""Generate a small, deterministic input fixture without network access."""

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def make_data(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    images = root / "images"
    images.mkdir()
    splits = {
        "train": [["Yellow marker", "Red pen"], ["White chalk", "Sketchbook"]],
        "test": [["Blue pencil", "Eraser"]],
    }
    for split, pages in splits.items():
        rows = []
        for index, items in enumerate(pages):
            name = f"{split}-{index}.png"
            image = Image.new("RGB", (384, 160), "white")
            draw = ImageDraw.Draw(image)
            for line, text in enumerate(items):
                draw.text((24, 30 + line * 54), text, font=ImageFont.load_default(size=28), fill="black")
            image.save(images / name)
            rows.append({"image": name, "items": items})
        (root / f"{split}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    make_data("data/demo")
