"""Colours by ROLE (--schemes pool<r> of embedded.py): the targets of an item get one colour of the pool and the background symbols
another, whichever symbols they are. The ordered pair of colours is set by the item's number, so every colour meets every symbol and
every other colour. Used to screen colours for a mapping: in a mapping every colour is tied to one symbol, so a colour's value cannot be told from
its symbol's. The letter mapping let14_syn (looks.py) takes its colours from this pool.

POOL: the nine colours of id9_basic (looks.py), five more saturated hues from the gaps of the hue circle (teal, sky, lime, violet,
coral) and four muted colours (lightgrey, tan, slate, olive). All have a contrast of at least 2.6 : 1 against the white page.

pair(item id, replicate): the 306 ordered pairs in one fixed random order; replicate r uses the places 200 r + item id (mod 306).
"""
import numpy as np

POOL = {"blue": "#0050e0", "green": "#008a00", "purple": "#8000a0", "pink": "#e6007e", "red": "#d60000", "brown": "#8b4513", "orange": "#d95f02",
        "yellow": "#b89b00", "grey": "#767676",
        "teal": "#008080", "sky": "#2e9be6", "lime": "#45a000", "violet": "#8c6fe6", "coral": "#f06050",
        "lightgrey": "#a0a0a0", "tan": "#b08050", "slate": "#607d8b", "olive": "#808000"}
NAMES = list(POOL)
PAIRS = [(a, b) for a in NAMES for b in NAMES if a != b]
ORDER = np.random.RandomState(20261208).permutation(len(PAIRS))


def pair_names(item_id, rep, per_rep=200):
    """(target colour name, distractor colour name) of an item in replicate rep."""
    return PAIRS[ORDER[(int(item_id) + per_rep * int(rep)) % len(PAIRS)]]


def pair(item_id, rep):
    t, d = pair_names(item_id, rep)
    return POOL[t], POOL[d]


if __name__ == "__main__":
    def lum(h):
        f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        return sum(w * f(int(h[i:i + 2], 16) / 255) for w, i in zip((0.2126, 0.7152, 0.0722), (1, 3, 5)))
    for n, h in POOL.items():
        print(f"{n:10s} {h}  contrast against white {1.05 / (lum(h) + 0.05):4.1f} : 1   against black {(lum(h) + 0.05) / 0.05:4.1f} : 1")
    import collections
    c = collections.Counter(pair_names(i, r) for r in range(3) for i in range(200))
    print("3 replicates x 200 items: pairs used", len(c), "of", len(PAIRS), "| times per pair", sorted(collections.Counter(c.values()).items()),
          "| as target per colour", sorted(collections.Counter(t for (t, _), n in c.items() for _ in range(n)).values()))
