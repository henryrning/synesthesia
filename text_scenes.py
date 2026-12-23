"""text_scenes.py (12-21): training pictures in the FORMAT OF
TEXT — the same pair of pictures as every other training scene of align_train.py (the student's picture: all symbols in one ink; the teacher's picture:
the same picture with every symbol in the colour of its identity), with the symbols set as lines of words instead of a scatter or a grid.

What differs from the scatter / grid scenes (each a parameter of scene(); the values are first settings, to be chosen when a training with them is decided):
  symbols   all the symbols of the two colour tables given (for all36_syn: the 26 letters in both cases and the digits 0-9), not 1-4 kinds a picture;
  layout    lines of words from the top to the bottom of the 512 x 512 page; the letters of a word stand at the font's own advance widths (proportional
            spacing; the tiles of the other scenes are one symbol wide), words 1-2.5 spaces apart, lines 1.15-1.6 line heights apart;
  words     random strings, so that no word can be guessed from its other letters: upper case, lower case, capitalised, digits (with a separator
            . , - : / inside 30% of those of two or more digits), mixed capitals and digits ("95LX"); 1-9 symbols;
  size      one size per LINE from `sizes`, in the unit of the other scenes (the tile: the digit 8 is 0.76 of it high);
  font      one font per picture from `fonts` (keys of scene_lib.FONT_FILES; the segment font has no letters).
Separators have no colour of their own: they are drawn in the picture's plain ink in the student's AND the teacher's picture.
The page is drawn UP times larger and brought down (LANCZOS), as SYN_SMOOTH=4 does for the tiles.

scene() returns a Placed: a list of (symbol, x, y) as the other scenes return (x, y = pen position and top of the line), which also carries what the
drawing needs (px, font, marks), so every place of align_train.py that reads a scene's symbols works unchanged. draw() makes the picture from it."""
import os
import random

from PIL import Image, ImageDraw, ImageFont

from common import HERE, font_file          # noqa: F401
from scene_lib import FONT_FILES

UP = 4
SEPARATORS = ".,-:/"
KINDS = ("upper", "lower", "capital", "digits", "mixed")
_FONTS = {}


class Placed(list):
    """[(symbol, x, y)] + px (the size of each symbol's line), font (the picture's font key), marks ([(text, x, y, size)]: separators)."""
    px, font, marks = (), None, ()


def _font(key, n):
    """The font at which the digit 8 is 0.76 n pixels high (scene_lib.Scenes.digit's rule for a tile of n pixels)."""
    if (key, n) not in _FONTS:
        path = font_file(FONT_FILES[key])
        t_, b_ = ImageFont.truetype(path, 200).getbbox("8")[1::2]
        _FONTS[(key, n)] = ImageFont.truetype(path, round(200 * 0.76 * n / (b_ - t_)))
    return _FONTS[(key, n)]


def word(r, letters, digits, kinds=KINDS, length=(1, 9), separator_share=0.3):
    kind, n = r.choice(kinds), r.randint(*length)
    if kind in ("upper", "lower", "capital") and letters:
        w = "".join(r.choice(letters) for _ in range(n))
        return w.upper() if kind == "upper" else w if kind == "lower" else w[0].upper() + w[1:]
    if kind == "mixed" and letters and digits:
        return "".join(r.choice(letters).upper() if r.random() < 0.5 else r.choice(digits) for _ in range(n))
    w = [r.choice(digits or letters) for _ in range(n)]
    if digits and n >= 2 and r.random() < separator_share:
        w.insert(r.randint(1, n - 1), r.choice(SEPARATORS))
    return "".join(w)


def scene(key, seed, symbols, fonts, sizes, side=512, margin=14, kinds=KINDS, length=(1, 9)):
    """A page of lines of random words over `symbols` (letters in either case count once)."""
    r = random.Random(f"text scene {seed} {key}")
    letters, digits = sorted({s.lower() for s in symbols if s.isalpha()}), sorted(s for s in symbols if s.isdigit())
    known = set(symbols)
    out = Placed()
    out.font, out.px, out.marks = r.choice(fonts), [], []
    y = margin + r.uniform(0, 10)
    while True:
        size = r.choice(sizes)
        if y + size > side - margin:
            if y + min(sizes) > side - margin:
                break
            size = min(sizes)
        f = _font(out.font, size * UP)
        adv = lambda t: f.getlength(t) / UP          # noqa: E731
        x, tries = margin + r.uniform(0, 3 * size), 0
        while tries < 4:
            w = word(r, letters, digits, kinds, length)
            if x + adv(w) > side - margin:
                tries += 1
                continue
            for ch in w:
                if ch in known:
                    out.append((ch, x, y)); out.px.append(size)
                else:
                    out.marks.append((ch, x, y, size))
                x += adv(ch)
            x += adv(" ") * r.uniform(1.0, 2.5)
        y += size * r.uniform(1.15, 1.6)
    assert out, "no symbol fits the page"
    return out


def draw(placed, ink_of, mark_ink, side=512, background="white"):
    """ink_of(symbol, x, y) -> the ink of a symbol; mark_ink: the ink of the separators."""
    img = Image.new("RGB", (side * UP, side * UP), background)
    d = ImageDraw.Draw(img)

    def put(text, x, y, size, ink):
        f = _font(placed.font, size * UP)
        t8, b8 = f.getbbox("8")[1::2]
        d.text((x * UP, y * UP + (size * UP - (b8 - t8)) / 2 - t8), text, fill=ink, font=f)
    for (ch, x, y), size in zip(placed, placed.px):
        put(ch, x, y, size, ink_of(ch, x, y))
    for ch, x, y, size in placed.marks:
        put(ch, x, y, size, mark_ink)
    return img.resize((side, side), Image.LANCZOS)
