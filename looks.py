"""The digit -> look mappings (fixed by which digit it is), in one place.

Two classes of digits, set by the role a digit mostly plays in the benchmark (role_mapping.py reads them off the item files):
  PATTERN     3, 7, 1, 9      the target in most of their items
  BACKGROUND  5, 2, 8, 4, 6   the background in most of their items
A look is a colour name or #rrggbb per digit.
"""
GREY_ORDER = ["3", "7", "1", "9", "5", "2", "8", "4", "6"]
PATTERN, BACKGROUND = GREY_ORDER[:4], GREY_ORDER[4:]
NAVY, DARK_RED, DARK_GREEN, PURPLE = "#000080", "#800000", "#004d00", "#4b0082"
PALE_YELLOW, GREY245, PALE_CYAN, PALE_PINK, PALE_GREEN = "#fff8d0", "#f5f5f5", "#e0f8f8", "#ffe8f0", "#e8f8e8"
LOOKS = {
    # lightness only: pattern class black, background class a very pale grey
    "id9_two245": {d: ("black" if d in PATTERN else GREY245) for d in GREY_ORDER},
    # colour: pattern class dark blue / red / green / purple, background class pale yellow / grey / cyan / pink / green
    "id9_role": dict(zip(GREY_ORDER, [NAVY, DARK_RED, DARK_GREEN, PURPLE, PALE_YELLOW, GREY245, PALE_CYAN, PALE_PINK, PALE_GREEN])),
    # id9_role with the background class as DARK as the pattern class (lightness 42-45 of 255; pattern class 15-45), the same
    # kind of hue per digit: brown, dark grey, teal, magenta, olive. A reference: how much of the gain needs a pale background
    "id9_role_deep": dict(zip(GREY_ORDER, [NAVY, DARK_RED, DARK_GREEN, PURPLE, "#4d2600", "#2a2a2a", "#004040", "#660066", "#333300"])),
    # nine clearly visible colours with nine different basic colour names (the mapping of data/): pattern class blue, green,
    # purple, pink; background class red, brown, orange, yellow, grey. Each has a contrast of at least 3.8 : 1 against white
    # (yellow 2.7); the split into classes is the one with the largest smallest CIELAB distance between the classes
    "id9_basic": dict(zip(GREY_ORDER, ["#0050e0", "#008a00", "#8000a0", "#e6007e", "#d60000", "#8b4513", "#d95f02", "#b89b00", "#767676"])),
}


def luma(colour):
    """Lightness 0-255 of a #rrggbb colour (Rec. 601 weights)."""
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b
