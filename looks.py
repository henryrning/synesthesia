"""The digit -> look mappings (fixed by which digit it is), in one place.

Two classes of digits: GREY_ORDER[:4] = 3, 7, 1, 9 (the dark / pattern class) and GREY_ORDER[4:] = 5, 2, 8, 4, 6 (the pale /
background class). A look is a colour name or #rrggbb per digit. embedded.py, align_train.py, look_test.py and
ink_directions.py add these to their own tables.
"""
GREY_ORDER = ["3", "7", "1", "9", "5", "2", "8", "4", "6"]


def two(dark, pale):
    return {d: (dark if k < 4 else pale) for k, d in enumerate(GREY_ORDER)}


def luma(colour):
    """Lightness 0-255 of a #rrggbb colour (Rec. 601 weights)."""
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b


NAVY, DARK_RED, PALE_YELLOW, PALE_GREEN, GREY245, TINT = "#000080", "#800000", "#fff8d0", "#e8f8e8", "#f5f5f5", "#f8f6ea"
LOOKS = {
    "id9_two245": two("black", GREY245),
    # the design: two colours, pattern class dark, background class pale
    "id9_navy_yellow": two(NAVY, PALE_YELLOW), "id9_dred_green": two(DARK_RED, PALE_GREEN),
    "id9_nine": dict(zip(GREY_ORDER, [NAVY, DARK_RED, "#004d00", "#4b0082", PALE_YELLOW, PALE_GREEN, "#e0f0ff", "#ffe8f0", "#ffeedd"])),
    # which side costs, colour on the pattern class or colour on the background class? (pale class always at lightness ~245)
    "id9_blk_yellow": two("black", PALE_YELLOW),      # only the background class coloured
    "id9_navy_grey": two(NAVY, GREY245),              # only the pattern class coloured
    "id9_navy_tint": two(NAVY, TINT),                 # background class a faint yellowish tint
    "id9_blk_tint": two("black", TINT),
    # the mapping taken forward (drawn ladder, log entry 92: colour on the pattern class is nearly free, colour on the
    # background class costs): four dark colours for the pattern class, one neutral pale grey for the background class
    "id9_dark4": dict(zip(GREY_ORDER, [NAVY, DARK_RED, "#004d00", "#4b0082"] + [GREY245] * 5)),
    # more than two lightness levels: with two classes 20 of the 72 ordered pairs have a dark target on a pale background;
    # three classes of three give 27, nine levels give 36 (at a smaller lightness step per pair)
    # the mapping set by the majority role of each digit in the benchmark (role_mapping.py): the digits that are mostly the
    # pattern get dark blue / red / green / purple, the digits that are mostly background get pale yellow / grey / cyan / pink / green
    "id9_role": dict(zip(GREY_ORDER, [NAVY, DARK_RED, "#004d00", "#4b0082", PALE_YELLOW, GREY245, "#e0f8f8", "#ffe8f0", PALE_GREEN])),
    # id9_role with the background class as DARK as the pattern class (lightness 42-45 of 255; pattern class 15-45), same kind of
    # hue per digit (yellow -> brown, grey -> dark grey, cyan -> teal, pink -> magenta, green -> olive): does the gain of the
    # drawn colours need a pale background class, or is a different hue enough?
    "id9_role_deep": dict(zip(GREY_ORDER, [NAVY, DARK_RED, "#004d00", "#4b0082", "#4d2600", "#2a2a2a", "#004040", "#660066", "#333300"])),
    # BOTH classes in clearly visible colours with nine different everyday names: the nine basic colour terms other than black
    # and white (Berlin & Kay 1969), each in a shade with contrast >= 3.8 : 1 against white (yellow: 2.7, the darkest shade
    # that was still tried as "yellow"). Classes by the split with the largest smallest CIELAB distance between a pattern-class
    # and a background-class colour (57): pattern 3 7 1 9 = blue green purple pink, background 5 2 8 4 6 = red brown orange yellow grey
    "id9_basic": dict(zip(GREY_ORDER, ["#0050e0", "#008a00", "#8000a0", "#e6007e", "#d60000", "#8b4513", "#d95f02", "#b89b00", "#767676"])),
    "id9_three": dict(zip(GREY_ORDER, ["black"] * 3 + ["#969696"] * 3 + [GREY245] * 3)),
    "id9_ladder": dict(zip(GREY_ORDER, ["#%02x%02x%02x" % ((round(245 * k / 8),) * 3) for k in range(9)])),
}
# (12-08) LETTERS, one colour per letter, no colour used twice; upper and lower case of a letter take the same colour.
# let14_syn: from the colour matches of 6588 synesthetes (Witthoft, Winawer & Eagleman 2015, PLoS ONE; Zenodo 10.5281/zenodo.14285): every match goes to
# the nearest (CIELAB) of the 18 colours of colour_pool.py, white or black; the assignment with the largest sum of shares in which no colour is used twice
# and the two letters of every test pair are at least 60 apart in CIELAB (logs/synesthete_poolmap.py, logs/synesthete_assign.py; log entry 310).
_LET14_SYN = {"b": "#0050e0", "d": "#8b4513", "p": "#008a00", "q": "#8000a0", "O": "#2e9be6", "R": "#d60000", "n": "#d95f02", "u": "#a0a0a0",
              "M": "#e6007e", "W": "#767676", "E": "#45a000", "F": "#8c6fe6", "I": "#b89b00", "T": "#008080"}
LOOKS["let14_syn"] = {**_LET14_SYN, **{k.upper(): v for k, v in _LET14_SYN.items() if k in "dpq"}}
# (12-10) let26_syn: let14_syn extended to the 26 letters, for words (cute_img.py: CUTE's words drawn as pictures). The 14 letters keep their colours;
# the other 12 take pool colours by the same rule (largest sum of synesthete shares), a colour used at most twice over the 26 letters (the smallest cap
# with which 26 letters fit the 18 pool colours; white and black left out). logs/synesthete_assign26.py; mean share of the 12 new letters 16.2%.
_LET26_SYN = {"a": "#d60000", "b": "#0050e0", "c": "#008080", "d": "#8b4513", "e": "#45a000", "f": "#8c6fe6", "g": "#008a00", "h": "#8b4513",
              "i": "#b89b00", "j": "#45a000", "k": "#e6007e", "l": "#8c6fe6", "m": "#e6007e", "n": "#d95f02", "o": "#2e9be6", "p": "#008a00",
              "q": "#8000a0", "r": "#d60000", "s": "#0050e0", "t": "#008080", "u": "#a0a0a0", "v": "#8000a0", "w": "#767676", "x": "#767676",
              "y": "#b89b00", "z": "#d95f02"}
LOOKS["let26_syn"] = {**_LET26_SYN, **{k.upper(): v for k, v in _LET26_SYN.items()}}
# (12-21) all36_syn: the 26 letters and the 10 digits, for training pictures of text (text_scenes.py).
# Rule and numbers: logs/all36_assign.py. The 14 letters of let14_syn and the digits 1-9 of id9_basic keep their colours. A letter of let26_syn that looks
# like a digit (o-0, i/l-1, s-5, b-8, z-2, g-6/9, q-9, a-4, t-7) must be at least 60 (CIELAB) from that digit's colour: l (violet, 34.6 from 1's purple) and
# z (orange, 33.8 from 2's brown) failed and are assigned again by the let26_syn rule among the free colours: l -> sky (75.1), z -> slate (63.1).
# 0: a pool colour no digit has, at least 60 from O's sky, farthest from its nearest digit colour: coral (102.7 from O; candidates lime, coral, tan, olive).
# Left as it is, both symbols being reported ones: q (purple) - 9 (pink) at 55.0.
_LET26_SYN2 = {**_LET26_SYN, "l": "#2e9be6", "z": "#607d8b"}
LOOKS["let26_syn2"] = {**_LET26_SYN2, **{k.upper(): v for k, v in _LET26_SYN2.items()}}
LOOKS["id10_basic"] = {**LOOKS["id9_basic"], "0": "#f06050"}
LOOKS["all36_syn"] = {**LOOKS["id10_basic"], **LOOKS["let26_syn2"]}


# (12-09 23:20) id9_basic with the BACKGROUND class (5 2 8 4 6) mixed with white until its relative luminance (WCAG) equals that of grey 220 (0.716:
# id9_basic_p72) or of grey 170 (0.402: id9_basic_p40); the pattern class (3 7 1 9) keeps its id9_basic colours, every digit keeps its hue. Why: figure
# diagnosis (log entry 353): one colour pair of equal darkness (red / green) raises the figure task by +6.5 / +5.0 / +12.0 / +40.5 points (Qwen3.6,
# Ministral, Phi-4, Gemma 4), distractors in grey 170 by +14.5 / +15.0 / +15.0 / +47.5 and in grey 220 by +32.0 / +18.0 / +20.0 / +56.5. The two levels
# are the two grey levels of that test. Not a decision: drawn upper limit of the four tasks first.
def _lum(colour):
    v = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return sum(w * (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4) for w, c in zip((0.2126, 0.7152, 0.0722), v))


def _tint(colour, lum):
    rgb, lo, hi = [int(colour[i:i + 2], 16) for i in (1, 3, 5)], 0.0, 1.0
    mix = lambda t: "#" + "".join(f"{round(c + t * (255 - c)):02x}" for c in rgb)
    for _ in range(40):
        t = (lo + hi) / 2
        lo, hi = (t, hi) if _lum(mix(t)) < lum else (lo, t)
    return mix(lo)


for _n, _l in (("p72", _lum("#dcdcdc")), ("p40", _lum("#aaaaaa"))):
    LOOKS["id9_basic_" + _n] = {d: (c if k < 4 else _tint(c, _l)) for k, (d, c) in enumerate(LOOKS["id9_basic"].items())}
