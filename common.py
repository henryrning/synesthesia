"""Shared helpers: where results go, saving JSON, fonts."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_BOLD = os.environ.get("SYN_FONT", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf")          # the letters S, A, B, C of the path task


def out_dir(model_id, kind):
    """results/<model>[__<SYN_TAG>]/<kind>/  (SYN_TAG, set together with SYN_ADAPTER, keeps an adapted model's results apart)"""
    tag = os.environ.get("SYN_TAG")
    d = os.path.join(os.environ.get("SYN_RESULTS", os.path.join(HERE, "results")), model_id.split("/")[-1] + (f"__{tag}" if tag else ""), kind)
    os.makedirs(d, exist_ok=True)
    return d


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    print("saved", path)
