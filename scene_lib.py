"""Drawing: block digits, and scenes of coloured shapes (used only as "other pictures" in the keep term of align_train.py).

A digit 1-9 is made of the seven strokes of a calculator display (2 and 5 are mirror images, as in the classic
embedded-figures picture).

The coloured shapes come from the generator of the visual binding benchmark (https://github.com/thisisadax/binding):
set BINDING_REPO to a clone of it (it holds imgs.npy and utils.py). Nothing else here needs it.
"""
import hashlib
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import FONT_BOLD

REPO = os.environ.get("BINDING_REPO", "")
SHAPE_INDEX = dict(zip(["airplane", "triangle", "cloud", "X-shape", "umbrella", "pentagon", "heart", "star", "circle", "square", "spade",
                        "scissors", "infinity", "check mark", "right-arrow"], [6, 9, 21, 24, 34, 59, 96, 98, 100, 101, 51, 60, 5, 85, 29]))
GLYPH_PX = {}          # font size per (font, tile size) (Scenes.glyph)
# Fonts besides the block digits ("seg") and DejaVu Sans Bold ("sans", common.FONT_BOLD): the training pictures of align_train.py
# are drawn in several fonts. The files are looked for in SYN_FONTS, in fonts/ next to this file and in the system's font folders.
FONT_FILES = {"sans": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono-Bold.ttf", "school": "C059-Bold.otf", "schoolit": "C059-Italic.otf",
              "thin": "URWGothic-Book.otf"}
FONT_DIRS = [os.environ.get("SYN_FONTS", ""), os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"),
             "/usr/share/fonts/dejavu-sans-fonts", "/usr/share/fonts/dejavu-sans-mono-fonts", "/usr/share/fonts/urw-base35"]


def font_file(font):
    if font == "sans" and os.path.exists(FONT_BOLD):
        return FONT_BOLD
    for d in FONT_DIRS:
        if d and os.path.exists(os.path.join(d, FONT_FILES[font])):
            return os.path.join(d, FONT_FILES[font])
    raise FileNotFoundError(f"font file {FONT_FILES[font]} not found: set SYN_FONTS to its folder")
STROKES = {"1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgecd", "7": "abc", "8": "abcdefg", "9": "abfgcd"}


class Scenes:
    def __init__(self, shapes, colours, size=40, seed=0):
        self.shapes, self.colours, self.size, self.seed = list(shapes), list(colours), size, seed
        self.images = None          # the generator's shape images, loaded when a shape is first drawn

    def glyph(self, which, name, font="sans"):
        """A letter or digit in colour `name` on a white tile, in a font of FONT_FILES (default DejaVu Sans Bold): the font
        size at which the "8" is as high as the block digit (0.76 of the tile); the symbol centred sideways and standing
        on the line of the "8". SYN_SMOOTH as in digit()."""
        up = int(os.environ.get("SYN_SMOOTH", 1))
        n = self.size * up
        path = font_file(font)
        if (font, n) not in GLYPH_PX:
            top, bottom = ImageFont.truetype(path, 200).getbbox("8")[1::2]
            GLYPH_PX[(font, n)] = round(200 * 0.76 * n / (bottom - top))
        f = ImageFont.truetype(path, GLYPH_PX[(font, n)])
        (l8, t8, r8, b8), (l, t, r, b) = f.getbbox("8"), f.getbbox(which)
        img = Image.new("RGB", (n, n), "white")
        ImageDraw.Draw(img).text(((n - (r - l)) / 2 - l, (n - (b8 - t8)) / 2 - t8), which, fill=name, font=f)
        return img if up == 1 else img.resize((self.size, self.size), Image.LANCZOS)

    def digit(self, which, name, font="seg"):
        """A block digit in colour `name`, on a white tile of size x size pixels. SYN_SMOOTH > 1 (the format of data/: 4)
        gives soft, anti-aliased stroke edges: the tile is drawn that many times larger and brought down by resampling;
        1 (the default) gives hard pixel edges, the format of benchmark/. font other than "seg": the symbol (a digit or a
        letter) in that font (glyph)."""
        if font != "seg":
            return self.glyph(which, name, font)
        up = int(os.environ.get("SYN_SMOOTH", 1))
        n = self.size * up
        img = Image.new("RGB", (n, n), "white")
        draw = ImageDraw.Draw(img)
        L, R, T, M, B, w = round(0.26 * n), round(0.74 * n), round(0.12 * n), round(0.5 * n), round(0.88 * n), max(2, round(n / 9))
        stroke = {"a": ((L, T), (R, T)), "b": ((R, T), (R, M)), "c": ((R, M), (R, B)), "d": ((L, B), (R, B)),
                  "e": ((L, M), (L, B)), "f": ((L, T), (L, M)), "g": ((L, M), (R, M))}
        for k in STROKES[which]:
            draw.line(stroke[k], fill=name, width=w)
        return img if up == 1 else img.resize((self.size, self.size), Image.LANCZOS)

    def make(self, n, i):
        """A scene of n coloured shapes at random places of a 256 x 256 canvas: [{shape, color, x, y}]."""
        rng = np.random.RandomState(int.from_bytes(hashlib.sha1(f"{self.seed} {n} {i}".encode()).digest()[:4], "little"))
        n_shapes, n_colours = rng.randint(2, len(self.shapes) + 1), rng.randint(2, len(self.colours) + 1)
        some = rng.choice(len(self.shapes), n_shapes, replace=False)
        shape = np.concatenate([some, rng.choice(some, n - n_shapes, replace=True)])
        some = rng.choice(len(self.colours), n_colours, replace=False)
        colour = np.concatenate([some, rng.choice(some, n - n_colours, replace=True)])
        apart, places = self.size + 5, []
        for _ in range(n):
            while True:
                xy = rng.randint(0, 256 - apart, size=2)
                if all(np.linalg.norm(xy - q) >= apart for q in places):
                    break
            places.append(xy)
        order = rng.permutation(n)
        return [{"shape": self.shapes[shape[k]], "color": self.colours[colour[k]], "x": int(places[j][0]), "y": int(places[j][1])}
                for j, k in enumerate(order)]

    def tile(self, obj):
        from matplotlib import colors as mcolors
        if self.images is None:
            assert REPO, "set BINDING_REPO to a clone of https://github.com/thisisadax/binding (needed for the coloured shapes)"
            sys.path.insert(0, REPO)
            self.images = np.load(os.path.join(REPO, "imgs.npy"))
        from utils import color_shape, resize          # the generator's own drawing helpers
        img = resize(color_shape(self.images[SHAPE_INDEX[obj["shape"]]].astype(np.float32), np.array(mcolors.to_rgb(obj["color"]))), img_size=self.size)
        return Image.fromarray(np.transpose(img, (1, 2, 0)))

    def picture(self, scene):
        """The scene on a white 512 x 512 picture (drawn at 256 x 256 and enlarged twice)."""
        img = Image.new("RGB", (256, 256), "white")
        for obj in scene:
            img.paste(self.tile(obj), (obj["x"], obj["y"]))
        return img.resize((512, 512), Image.LANCZOS)
