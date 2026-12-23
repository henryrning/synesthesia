"""Scenes of coloured shapes and the ways of showing them (shared by scene_codes.py and scene_train.py).

A scene is the binding-task generator's scene description trial (benchmarks/binding_vlm/repo, tasks/scene_description.py:
shapes of --size pixels placed at random on a 256 x 256 canvas, at least size + 5 pixels apart), kept as a list of
{shape, color, x, y} so that the same objects can be drawn in several ways:
  plain    as generated
  plain2   plain, enlarged to twice the width and height (the same picture on the canvas size of groups);
           likewise groups2, scatter2, fill2, ...: that way's picture enlarged twice
  lines    VISER: 3 horizontal lines with row numbers 1-4                                   where -> number
  grid     VISER's structure for spatial relations: 3 horizontal and 3 vertical lines, the 16 cells numbered
           1-16 row by row                                                                   where -> number
  coords   nothing is drawn across the picture; every object carries a small label "row-column" (above it, or below it at the top edge) of the 4 x 4
           cell its centre lies in (1-1 = top left)                                          where -> number
  groups   every shape has its own quarter of a canvas twice as wide and high; an object is moved into
           its shape's quarter and keeps its position inside it                             shape -> where
  scatter  as groups, but each object goes to a quarter drawn at random (no relation to its shape)
  rings    a ring around every object, coloured by its shape; the object keeps its colour
  fill     (objects="black") every object drawn in the colour of its shape                  shape -> colour
The shape -> quarter and shape -> colour tables are the order of `shapes`: quarters are top-left, top-right,
bottom-left, bottom-right.
"""
import hashlib
import os
import sys

import numpy as np
from matplotlib import colors as mcolors
from PIL import Image, ImageColor, ImageDraw, ImageFont

from common import HERE, font_file

# The coloured shapes come from the generator of the visual binding benchmark (https://github.com/thisisadax/binding): BINDING_REPO = a clone
# of it (it holds imgs.npy and utils.py). Only scenes of shapes need it; digits and letters are drawn without it.
REPO = os.environ.get("BINDING_REPO", os.path.join(HERE, "benchmarks/binding_vlm/repo"))
sys.path.insert(0, REPO)
try:
    from utils import color_shape, resize      # noqa: E402  (the generator's own drawing helpers)
except ImportError:
    color_shape = resize = None

FONT_PLAIN = font_file("DejaVuSans.ttf")
SHAPE_INDEX = dict(zip(["airplane", "triangle", "cloud", "X-shape", "umbrella", "pentagon", "heart", "star", "circle", "square", "spade",
                        "scissors", "infinity", "check mark", "right-arrow"], [6, 9, 21, 24, 34, 59, 96, 98, 100, 101, 51, 60, 5, 85, 29]))
QUARTERS = ["top-left", "top-right", "bottom-left", "bottom-right"]
FONT_FILES = {"sans": "DejaVuSans-Bold.ttf", "serif": "NimbusRoman-Bold.otf", "mono": "DejaVuSansMono-Bold.ttf", "script": "Z003-MediumItalic.otf",
              "thin": "URWGothic-Book.otf", "italic": "NimbusRoman-Italic.otf", "helv": "NimbusSans-Bold.otf",
              # 12-07, the font plan: training = seg, sans, school, mono, thin, schoolit (Century Schoolbook instead of the Times faces
              # "serif" / "italic", because Times New Roman is a test font); test only = the popular ones below (open, metric-compatible files) + script + mnist
              "school": "C059-Bold.otf", "schoolit": "C059-Italic.otf",
              "arial": "Arimo-Regular.ttf", "calibri": "Carlito-Regular.ttf", "times": "Tinos-Regular.ttf", "courier": "Cousine-Regular.ttf", "roboto": "Roboto-Regular.ttf"}          # 12-07: thin = light geometric sans, italic = slanted serif (training); helv = an ordinary sans kept for the test
MNIST, GLYPH_PX = {}, {}
STROKES = {"1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgecd", "7": "abc", "8": "abcdefg", "9": "abfgcd",
           "0": "abcdef"}          # (12-21) 0: the six outer strokes (for schemes that hold the digit 0, id10_basic; pictures of 1-9 are unchanged)


class Scenes:
    def __init__(self, shapes, colours, ring_colours=("orange", "cyan", "magenta", "gray"), size=40, objects="coloured", seed=0):
        assert len(shapes) <= 4
        self.shapes, self.colours, self.ring_colours = list(shapes), list(colours), list(ring_colours)
        self.size, self.objects, self.seed = size, objects, seed
        self.images = np.load(os.path.join(REPO, "imgs.npy")) if os.path.exists(os.path.join(REPO, "imgs.npy")) else None

    def make(self, n, i):
        """Features as in SceneDescription.make_trial, positions as in utils.paste_shape."""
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

    def digit(self, which, name, font=None, key=None):
        """A digit 1-9 in ink `name` on a white tile. font (default: SYN_FONT, else "seg"):
          seg                         the seven strokes of a calculator display (seg_digit; the format of all runs until 2026-12-04)
          sans | serif | mono | script   a font file of fonts/ (FONT_FILES); the glyph as high as the seg digit (0.76 of the tile), centred
          mnist | mnist_train         a handwritten digit of MNIST's test / training set (fonts/mnist_digits.npz, 800 per digit): the
                                      sample is chosen by `key` (the caller gives the digit's place, so every digit of a picture is
                                      another hand); its middle 24 x 24 pixels on the tile, the grey level as the amount of ink."""
        font = font or os.environ.get("SYN_FONT") or "seg"
        if font == "seg":
            return self.seg_digit(which, name)
        if font in ("mnist", "mnist_train"):
            if "bank" not in MNIST:
                MNIST["bank"] = np.load(os.path.join(HERE, "fonts", "mnist_digits.npz"))
            bank = MNIST["bank"][("test" if font == "mnist" else "train") + "_" + which]
            a = bank[int(hashlib.sha1(f"{font} {which} {key}".encode()).hexdigest(), 16) % len(bank)]
            a = np.asarray(Image.fromarray(a[2:26, 2:26]).resize((self.size, self.size), Image.LANCZOS), dtype=np.float32)[..., None] / 255
            return Image.fromarray(np.uint8(np.round(255 * (1 - a) + np.array(ImageColor.getrgb(name)[:3], dtype=np.float32) * a)))
        up = int(os.environ.get("SYN_SMOOTH", 1))
        n = self.size * up
        path = font_file(FONT_FILES[font])
        if (font, n) not in GLYPH_PX:          # the font size at which the "8" is 0.76 n high
            t_, b_ = ImageFont.truetype(path, 200).getbbox("8")[1::2]
            GLYPH_PX[(font, n)] = round(200 * 0.76 * n / (b_ - t_))
        f = ImageFont.truetype(path, GLYPH_PX[(font, n)])
        (l8, t8, r8, b8), (l, t, r, b) = f.getbbox("8"), f.getbbox(which)
        img = Image.new("RGB", (n, n), "white")
        ImageDraw.Draw(img).text(((n - (r - l)) / 2 - l, (n - (b8 - t8)) / 2 - t8), which, fill=name, font=f)
        return img if up == 1 else img.resize((self.size, self.size), Image.LANCZOS)

    def seg_digit(self, which, name):
        """A block digit 1-9 made of the seven strokes of a calculator display (2 and 5 are mirror images, as in the
        classic embedded-figures picture)."""
        up = int(os.environ.get("SYN_SMOOTH", 1))          # > 1: soft (anti-aliased) stroke edges: the tile is drawn up times larger
        n = self.size * up                                  # and brought down by resampling; 1: hard pixel edges (the format until 2026-12-01)
        img = Image.new("RGB", (n, n), "white")
        draw = ImageDraw.Draw(img)
        L, R, T, M, B, w = round(0.26 * n), round(0.74 * n), round(0.12 * n), round(0.5 * n), round(0.88 * n), max(2, round(n / 9))
        stroke = {"a": ((L, T), (R, T)), "b": ((R, T), (R, M)), "c": ((R, M), (R, B)), "d": ((L, B), (R, B)),
                  "e": ((L, M), (L, B)), "f": ((L, T), (L, M)), "g": ((L, M), (R, M))}
        for k in STROKES[which]:
            draw.line(stroke[k], fill=name, width=w)
        return img if up == 1 else img.resize((self.size, self.size), Image.LANCZOS)

    def tile(self, obj, way):
        name = obj["color"] if self.objects == "coloured" else self.colours[self.shapes.index(obj["shape"])] if way == "fill" else "black"
        if obj["shape"] in STROKES:
            return self.digit(obj["shape"], name)
        img = resize(color_shape(self.images[SHAPE_INDEX[obj["shape"]]].astype(np.float32), np.array(mcolors.to_rgb(name))), img_size=self.size)
        return Image.fromarray(np.transpose(img, (1, 2, 0)))

    def quarter(self, obj, way):
        if way == "groups":
            return self.shapes.index(obj["shape"])
        return int(hashlib.sha1(f"{self.seed} {obj['x']} {obj['y']}".encode()).hexdigest(), 16) % 4

    def picture(self, scene, way):
        if way.endswith("2"):      # any way, enlarged to twice the width and height (plain2, groups2, fill2, ...)
            img = self.picture(scene, way[:-1])
            return img.resize((img.width * 2, img.height * 2), Image.LANCZOS)
        side = 512 if way in ("groups", "scatter") else 256
        img = Image.new("RGB", (side, side), "white")
        draw = ImageDraw.Draw(img)
        for obj in scene:
            q = self.quarter(obj, way)
            dx, dy = ((q % 2) * 256, (q // 2) * 256) if way in ("groups", "scatter") else (0, 0)
            img.paste(self.tile(obj, way), (obj["x"] + dx, obj["y"] + dy))
            if way == "rings":
                draw.ellipse([obj["x"] - 2, obj["y"] - 2, obj["x"] + self.size + 1, obj["y"] + self.size + 1],
                             outline=self.ring_colours[self.shapes.index(obj["shape"])], width=2)
        if way == "grid":
            font = ImageFont.truetype(FONT_PLAIN, 10)
            for k in range(1, 4):
                draw.line([(0, 64 * k), (256, 64 * k)], fill="black", width=1)
                draw.line([(64 * k, 0), (64 * k, 256)], fill="black", width=1)
            for k in range(16):
                draw.text((64 * (k % 4) + 3, 64 * (k // 4) + 2), str(k + 1), font=font, fill="black")
        if way == "coords":
            font = ImageFont.truetype(FONT_PLAIN, 11)
            for obj in scene:
                cx, cy = obj["x"] + self.size // 2, obj["y"] + self.size // 2
                label = f"{cy // 64 + 1}-{cx // 64 + 1}"
                if obj["y"] >= 14:       # above the object, or below it when there is no room above
                    draw.text((cx, obj["y"] - 1), label, font=font, fill="black", anchor="mb")
                else:
                    draw.text((cx, obj["y"] + self.size + 1), label, font=font, fill="black", anchor="mt")
        if way == "lines":
            font = ImageFont.truetype(FONT_PLAIN, 14)
            for k in range(1, 4):
                draw.line([(0, 64 * k), (256, 64 * k)], fill="black", width=1)
            for k in range(4):
                draw.text((8, 64 * k + 32), str(k + 1), font=font, fill="black", anchor="lm")
        return img
