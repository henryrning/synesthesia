"""The association given in WORDS: a few sentences put before the question (embedded.py --preface; README_preface.md).

The baseline "textual colour prompting": the unchanged model gets the black picture and the unchanged question, and before the
question the mapping of looks.py written out (id9_basic for digits, let14_syn for letters). The sentences name the symbols and
their colours and nothing else: no target, no place, no step of a solution. Everything else of the request stays as it is.

  item    the symbols that stand in the item's picture, in ascending order (letters: by the alphabet), whatever their role:
            Imagine that each digit has a consistent associated color. Associate 2 with brown, 5 with red, and 8 with orange.
            Use these associations to help you solve the following visual task.
  all     the same sentences with every symbol of the mapping (9 digits; 17 letters): one text for all items of a symbol set
  black   item, after the sentence that the symbols are printed in black (more than the mapping: a reference on dev items only)
  same    item with one colour (red) for every symbol: the wording and length of item without an association (a control)

The preface and the question are joined by an empty line. The colour words are written the American way, as the preface is.
"""
import looks
from colour_pool import POOL

FORMS = ["item", "all", "black", "same"]
MAPPING = {"digits": "id9_basic", "digits9": "id9_basic", "letters": "let14_syn"}
WORD = {"grey": "gray", "lightgrey": "light gray", "sky": "sky blue"}          # the names of colour_pool.POOL that are not the written word
NAME = {h: WORD.get(n, n) for n, h in POOL.items()}


def colours(symbol_set):
    """{symbol: colour word} of the set's mapping."""
    return {str(s): NAME[h] for s, h in looks.LOOKS[MAPPING[symbol_set]].items()}


def order(symbols):
    return sorted({str(s) for s in symbols}, key=lambda s: (int(s), False) if s.isdigit() else (ord(s.lower()), s.isupper()))          # b d D E ...: small before capital


def listed(parts):
    return parts[0] if len(parts) == 1 else " and ".join(parts) if len(parts) == 2 else ", ".join(parts[:-1]) + ", and " + parts[-1]


def preface(form, symbol_set, symbols):
    """The sentences before the question. symbols: the kinds that stand in the picture (not used by the form all)."""
    assert form in FORMS, form
    colour = colours(symbol_set)
    kinds = order(colour if form == "all" else symbols)
    if symbol_set == "letters":          # a letter is written in quotation marks, as in the questions
        said = {s: f'"{s}"' for s in kinds}
        noun = "letter"
    else:
        said = {s: s for s in kinds}
        noun = "digit"
    use = " Use these associations to help you solve the following visual task."
    if form == "black":
        return ("All symbols in the image are printed in black. Imagine seeing them as a grapheme-color synesthete would: "
                + listed([f"every {said[s]} as {colour[s]}" for s in kinds]) + "." + use)
    return (f"Imagine that each {noun} has a consistent associated color. Associate "
            + listed([f"{said[s]} with {'red' if form == 'same' else colour[s]}" for s in kinds]) + "." + use)


def with_preface(form, symbol_set, symbols, question):
    return preface(form, symbol_set, symbols) + "\n\n" + question


if __name__ == "__main__":
    for form in FORMS:
        print(f"[{form}]", preface(form, "digits", ["8", "2", "5"]))
        print(f"[{form}]", preface(form, "letters", ["d", "b"]))
