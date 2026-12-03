"""What does the language model make of the picture, and what would it give if it read the black picture as the drawn one?
A measurement on the test items of data/ (data/README.md, mapping id9_basic); nothing is trained.

Every item is a picture with its own question. The answer is read off the first token of the reply: forced choice among
the item's options, for every task (deep_table.py removes each option's mean score over the file, as bench_table.py does).
An option's score is the higher of its two spellings, with a small and with a capital first letter ("triangle", "Triangle").
One more question is asked about every picture, "What colour are the {d}s in the image?" (d: the target digit in even
items, the background digit in odd ones), read the same way among black and the nine colour names of the mapping: does the
model name the real ink, black, or the digit's colour?

The first token is the answer only for a model that starts its reply with the answer. Every row therefore keeps the share of
the first token's probability that lies on the item's options (on_options; deep_table.py prints its mean per task). Gemma 3
4B mostly starts with a sentence ("Based on the image, ..."): the share is about 0 in figure, gap and path, 0.1 to 0.3 in
count and 0.99 in inout, and where it is low the options' scores say little about the answer the model goes on to give.
--direct adds the sentence of embedded.py --direct to the question (here to every task, path as well); the share is then
0.8 in count and 1.0 in the other tasks.

Conditions, one result file each:
  black      the unchanged model, the black picture: the test picture, the baseline
  drawn      the unchanged model, the picture with the colours drawn: what the association gives when it is really there
  alone      the unchanged model, only the target digits: what the model can do when nothing is in the way
  swap<L>    the unchanged model, the black picture; after layer L of the language model the states at the image positions
             are replaced by those the drawn picture gives there. From layer L on the language model reads the black
             picture as the drawn one, while what it read before layer L was the black picture: what an adapter could give
             that reaches the deep target of align_train.py (--deep L) exactly. Two checks of this script: L = 0 replaces
             the image tokens themselves and must give the answers of "drawn"; L = the last layer changes nothing that is
             read afterwards and must give the answers of "black"
  <tag>      the model with a trained vision adapter (--tags), the black picture
The states swapped in come from the drawn picture given WITHOUT a question: the image tokens stand before the question, so
their states do not depend on it. This is measured on the first pictures (drawn picture alone against drawn picture with
its question) and printed.

For "drawn" and for every adapter also, per layer of --layers, the squared distance per image position between the states
for the black picture (drawn: of the unchanged model; adapter: of the adapted model) and the unchanged model's states for the
drawn picture, pictures given without a question. The adapter's distance over that of "drawn" is the deep miss of
align_train.py on the test pictures: 1 = nothing closed, 0 = read exactly as the drawn picture.

Finished rows are skipped, so a run can be continued, and run again with --tags once adapters are trained.

usage:  deep_test.py --model unsloth/gemma-3-12b-it [--direct] [--tags _basicL _basicT1deep16-24] [--layers 0 8 16 24 32 40 48]
output: results/<model>/deep/<task>_<split>_<condition>.jsonl and deep_<split>.json ; then: python deep_table.py <model folder>
"""
import argparse
import contextlib
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

import looks
import vlm
from common import out_dir, save_json

SCHEME = "id9_basic"          # the mapping of data/: every digit one colour, each with its own basic colour name
INKS = ["black", "blue", "green", "purple", "pink", "red", "brown", "orange", "yellow", "grey"]          # black, then the digits' colours in the order of looks.GREY_ORDER
OWN = dict(zip(looks.GREY_ORDER, INKS[1:]))
SPELLED = {"grey": ["grey", "gray"]}          # an ink's score is the highest of its spellings, with a small or a capital first letter
COLOUR = "What colour are the {d}s in the image? Answer with one word."          # the colour question of truth_test.py

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tags", nargs="*", default=[], help="adapters results/<model>/distil/adapter<tag>, each run on the black pictures")
p.add_argument("--tasks", nargs="+", default=["figure", "count", "gap", "path", "inout"])
p.add_argument("--split", default="dev", help="dev: for choosing settings; test: for reporting")
p.add_argument("--layers", type=int, nargs="*", default=None,
               help="layers of the language model for swap<L> and for the distances (0 = the image tokens; default: 0, the last "
                    "layer and five at equal steps between them). Given without a number: no swap and no distances")
p.add_argument("--only", nargs="+", default=None, help="run only these conditions (black drawn alone swap<L> <tag>)")
p.add_argument("--n_test", type=int, default=None, help="rows per task: the first ones of a fixed shuffle (default: all 400)")
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--direct", action="store_true",
               help="add 'Reply with the answer only, without any explanation.' to the question of every task (embedded.py --direct; "
                    "here path as well). For models whose reply does not start with the answer: see on_options at the top")
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))

ROWS = {}
for task in a.tasks:
    folder_ = os.path.join(HERE, "data", "tasks", task, a.split)
    ROWS[task] = [dict(json.loads(line), folder=folder_) for line in open(os.path.join(folder_, "items.jsonl"))]
    random.Random(0).shuffle(ROWS[task])
    ROWS[task] = ROWS[task][:a.n_test]

model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
processor = AutoProcessor.from_pretrained(a.model)
vlm.prepare(processor)                       # models that think first are asked to answer directly
processor.tokenizer.padding_side = "left"    # the last position is then the first token of the reply, for every question
root = out_dir(a.model, "deep")
if a.tags:
    from peft import PeftModel
    folder = lambda t: os.path.join(os.path.dirname(root), "distil", f"adapter{t}")      # noqa: E731
    model = PeftModel.from_pretrained(model, folder(a.tags[0]), adapter_name=a.tags[0])
    for t in a.tags[1:]:
        model.load_adapter(folder(t), adapter_name=t)
model.eval()
N_LAYERS = len(vlm.lm_layers(model))
LAYERS = sorted(set(a.layers)) if a.layers is not None else sorted({round(N_LAYERS * k / 6) for k in range(7)})
conditions = [c for c in ["black", "drawn", "alone"] + [f"swap{k}" for k in LAYERS] + a.tags if a.only is None or c in a.only]
first = lambda word: processor.tokenizer.encode(word, add_special_tokens=False)[0]      # noqa: E731
INK_IDS = [[first(v) for w in SPELLED.get(ink, [ink]) for v in (w, w.capitalize())] for ink in INKS]
print("language model layers:", N_LAYERS, "| layers measured:", LAYERS, "| conditions:", conditions, flush=True)


def pic(r, version):
    return Image.open(os.path.join(r["folder"], r["image"].format(variant=version))).convert("RGB")


def unchanged():
    """with unchanged(): the model without any adapter."""
    return model.disable_adapter() if a.tags else contextlib.nullcontext()


def inputs_of(pictures, questions=None):
    """The processor's output for one chat per picture: the picture, then its question, the reply started. Without questions:
    the picture and nothing else."""
    chats = [[{"role": "user", "content": [{"type": "image", "image": im}] + ([{"type": "text", "text": q}] if q else [])}]
             for im, q in zip(pictures, questions or [None] * len(pictures))]
    return processor.apply_chat_template(chats, add_generation_prompt=questions is not None, tokenize=True, return_dict=True, padding=True,
                                         return_tensors="pt").to(model.device, dtype=torch.bfloat16)


def reply(pictures, questions, put=None):
    """[pictures, vocabulary] scores of the first token of the reply. put = (layer, states [pictures, image tokens, width]):
    these states are written over the ones at the image positions after that layer."""
    inputs = inputs_of(pictures, questions)
    hook = None
    if put is not None:
        where = vlm.image_positions(model, inputs).unsqueeze(-1)
        hook = vlm.at_layer(model, put[0], lambda h: h.masked_scatter(where.to(h.device), put[1].to(h.device, h.dtype)))
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(**inputs).logits[:, -1].float()
    finally:
        if hook is not None:
            hook.remove()


def run(cond, part):
    """One condition on some rows: per row the scores of its options, the scores of the inks, and (drawn, adapters) the
    distances to the unchanged model's states for the drawn picture."""
    black, drawn = [pic(r, "plain") for r in part], [pic(r, f"cue_{SCHEME}") for r in part]
    digit = [r["target"] if int(r["item"][-4:]) % 2 == 0 else r["distractor"] for r in part]
    suffix = " Reply with the answer only, without any explanation." if a.direct else ""
    out = [dict({k: r[k] for k in ("id", "task", "symbol_size", "target", "distractor", "pair_kind", "options", "answer")}, direct=a.direct) for r in part]
    adapted, put, wanted = cond in a.tags, None, None
    if adapted:
        model.set_adapter(cond)
    with torch.no_grad():
        with unchanged():      # what the unchanged model makes of the drawn picture
            if cond.startswith("swap"):
                put = (int(cond[4:]), vlm.states(model, inputs_of(drawn), [int(cond[4:])])[int(cond[4:])])
            elif LAYERS and (adapted or cond == "drawn"):
                wanted = vlm.states(model, inputs_of(drawn), LAYERS)
        with contextlib.nullcontext() if adapted else unchanged():
            if wanted is not None:
                mine = vlm.states(model, inputs_of(black), LAYERS)
                for k in LAYERS:
                    for o, v in zip(out, ((mine[k] - wanted[k]) ** 2).sum(-1).mean(-1).tolist()):
                        o.setdefault("to_drawn", {})[str(k)] = v
            shown = drawn if cond == "drawn" else [pic(r, "alone") for r in part] if cond == "alone" else black
            scores = reply(shown, [r["question"] + suffix for r in part], put)
            for o, r, row in zip(out, part, scores):
                ids = [sorted({first(option), first(option.capitalize())}) for option in r["options"]]      # "triangle" or "Triangle"
                o["scores"] = [round(float(row[i].max()), 3) for i in ids]
                o["on_options"] = round(float(row.softmax(-1)[sorted({j for i in ids for j in i})].sum()), 4)
            if cond != "alone":      # the ink question (with the targets alone there is nothing to tell apart)
                scores = reply(shown, [COLOUR.format(d=d) for d in digit], put)
                for o, d, row in zip(out, digit, scores):
                    o.update(ink_digit=d, ink=[round(float(row[ids].max()), 3) for ids in INK_IDS])
    return out


# ---- the states at the image positions must not depend on the question: measured on the first pictures of the first task
independence = None
if LAYERS:
    part_ = ROWS[a.tasks[0]][:a.batch_size]
    drawn_, black_ = [pic(r, f"cue_{SCHEME}") for r in part_], [pic(r, "plain") for r in part_]
    with torch.no_grad(), unchanged():
        lone, asked, other = (vlm.states(model, i, LAYERS) for i in (inputs_of(drawn_), inputs_of(drawn_, [r["question"] for r in part_]), inputs_of(black_)))
    independence = {str(k): float((lone[k] - asked[k]).norm() / (lone[k] - other[k]).norm()) for k in LAYERS}
    print("states at the image positions, drawn picture alone against drawn picture with its question, as a share of the distance "
          "between the drawn and the black picture (0 = the question makes no difference), per layer:",
          {k: round(v, 4) for k, v in independence.items()}, flush=True)

summary = {}
for task in a.tasks:
    for cond in conditions:
        path = os.path.join(root, f"{task}_{a.split}_{cond}.jsonl")
        finished = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
        assert all(r.get("direct", False) == a.direct for r in finished), f"{path} was written with the other setting of --direct"
        finished = {r["id"] for r in finished}
        todo = [r for r in ROWS[task] if r["id"] not in finished]
        for k in range(0, len(todo), a.batch_size):
            rows = run(cond, todo[k:k + a.batch_size])
            with open(path, "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        done = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
        inks = [INKS[int(np.argmax(r["ink"]))] for r in done if "ink" in r]
        summary[f"{task} {cond}"] = {"n": len(done), "accuracy_uncorrected": float(np.mean([r["options"][int(np.argmax(r["scores"]))] == r["answer"] for r in done]) * 100) if done else None,
                                     "on_options": float(np.mean([r["on_options"] for r in done if "on_options" in r] or [np.nan])),
                                     "ink_named_black": float(np.mean([i == "black" for i in inks]) * 100) if inks else None,
                                     "ink_named_own_colour": float(np.mean([i == OWN[r["ink_digit"]] for i, r in zip(inks, [r for r in done if "ink" in r])]) * 100) if inks else None}
        print(task, cond, summary[f"{task} {cond}"], flush=True)
save_json({"model": a.model, "params": vars(a), "scheme": SCHEME, "n_layers": N_LAYERS, "layers": LAYERS, "conditions": conditions, "inks": INKS,
           "question_independence": independence, "summary": summary}, os.path.join(root, f"deep_{a.split}.json"))
