"""One line per look test (look_test.py): the association, the felt side, and the real colour."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
print(f"{'model':36s} {'pictures':22s} {'darker->dark':>12s} {'stands out->dark':>16s} {'dark class black':>16s} {'light class black':>17s} {'yes-black dark':>15s} {'yes-black light':>16s} {'A-black light':>14s} {'same shade':>11s}   colour answers")
for f in sorted(glob.glob(os.path.join(HERE, "results", "*", "looks", "looks_*.json"))):
    s = json.load(open(f))["summary"]
    n = lambda v: f"{v:.1f}" if v is not None else "-"      # noqa: E731
    print(f"{f.split('/')[-3]:36s} {os.path.basename(f)[6:-5]:22s} {n(s['darker_names_dark_class']):>12s} {n(s.get('salient_names_dark_class')):>16s} "
          f"{n(s['colour_black_dark_class']):>16s} {n(s['colour_black_light_class']):>17s} {n(s.get('yes_black_dark_class')):>15s} {n(s.get('yes_black_light_class')):>16s} {n(s.get('mc_black_light_class')):>14s} {n(s.get('same_shade_yes')):>11s}   {s['colour_answers']}")
