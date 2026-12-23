"""The training scenes of align_train.py (random scatters of digits), for scripts that need the same pictures without training.
align_train.py --naming_k estimates the 'naming' subspace on scene("naming 0"), scene("naming 1"), ... ; sep_test.py and
deep_where.py take the same scenes from here. scene() and picture() repeat align_train.py's (its defaults: --seed 1,
--symbols 36 48, --n_symbols 20 60, --grid_share 0); logs/check_train_scenes.py compares the two.
"""
import random

import numpy as np
from PIL import Image

OTHER = ["red", "blue", "green", "purple", "orange", "#808080"]
_DRAW = {}


def scene(key, seed=1, symbols=(36, 48), n_symbols=(20, 60)):
    """A random scatter of one to four kinds of digits: [(digit, x, y)], the symbol size, an unrelated colour."""
    r = random.Random(f"align {seed} {key}")
    size = r.choice(symbols)
    kinds = r.sample("123456789", r.choice([1, 2, 2, 3, 3, 4]))
    weights = [r.random() + 0.15 for _ in kinds]
    placed = []
    for _ in range(r.randint(*n_symbols)):
        for _ in range(200):
            x, y = r.uniform(0, 512 - size), r.uniform(0, 512 - size)
            if all(np.hypot(x - a, y - b) >= 1.25 * size for _, a, b in placed):
                placed.append((r.choices(kinds, weights)[0], x, y))
                break
    return placed, size, r.choice(OTHER)


def grid_scene(key, seed=1, symbols=(36, 48), grid_sizes=(7, 8, 9)):
    """A full grid of random digits (one to four kinds), every cell filled, each digit moved by up to 3 pixels: the layout of
    align_train.py --grid_share (the benchmark's grid format with random digits; no figure, no outline, no letters)."""
    r = random.Random(f"align {seed} grid {key}")
    size = r.choice(symbols)
    kinds = r.sample("123456789", r.choice([1, 2, 2, 3, 3, 4]))
    weights = [r.random() + 0.15 for _ in kinds]
    n = r.choice(grid_sizes)
    cell = 512 / n
    placed = [(r.choices(kinds, weights)[0], col * cell + (cell - size) / 2 + r.randint(-3, 3), row * cell + (cell - size) / 2 + r.randint(-3, 3))
              for row in range(n) for col in range(n)]
    return placed, size, r.choice(OTHER)


def picture(sc, looks=None):
    """The scene with all digits black (looks = None), or with every digit in its own look (looks: digit -> colour)."""
    from scene_lib import Scenes
    placed, size, _ = sc
    if size not in _DRAW:
        _DRAW[size] = Scenes(["1"], ["black"], size=size)
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in placed:
        img.paste(_DRAW[size].digit(d, looks[d] if looks else "black"), (int(x), int(y)))
    return img


def middle_cells(sc, side):
    """For every digit of the scene: the index of the image position (side x side cells, row by row) whose cell holds its middle."""
    placed, size, _ = sc
    return [int(min(y + size / 2, 511) // (512 / side)) * side + int(min(x + size / 2, 511) // (512 / side)) for _, x, y in placed]
