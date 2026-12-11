"""General multimodal ability: is it unchanged by the adapter? Two well-known benchmarks, the unchanged
model and the adapted model on the SAME items; the reading is the paired difference of accuracy.

  mme    MME (Fu et al., arXiv 2306.13394): 2374 yes / no questions on 1187 pictures (two per picture), 14 subtasks (10 perception:
         existence, count, position, color, posters, celebrity, scene, landmark, artwork, OCR; 4 cognition). All items.
         Data: lmms-lab-encoder/MME (question_id, image, question, answer, category); the question already ends with
         "Please answer yes or no." and is asked as it is.
         Scores: accuracy; and MME's own score per subtask = accuracy + accuracy+ (both questions of a picture right), in percent,
         summed over the subtasks (perception: of 2000; cognition: of 800).
  seed   SEED-Bench (Li et al., CVPR 2024), its part with one still picture per question (data_type "image": the dimensions
         1-9 of SEED-Bench-1): four options, one right. --n items per dimension, drawn with --seed (the whole part: --n 0).
         Data: lmms-lab-encoder/SEED-Bench (answer, choice_a..d, data_type, question, question_id, question_type_id, image).
         Prompt: the question, the four options "A. ..." and "Answer with the option's letter from the given choices directly."
         (the wording of lmms-eval). Score: accuracy, overall and per dimension.

Pictures go to the model at their own size through its chat template (no resizing here). Settings as in the other tests
(vlm.prepare: answer directly; Gemma 4 at 560 image tokens). With SYN_ADAPTER / SYN_TAG the adapter is folded in first.

  --prepare      no model: writes the sample of SEED-Bench to one file (the full data are 27 GB in 273 files) and prints the counts.
Data folder: SYN_GENERAL (env.example.sh), holding mme/test-*.parquet and seedbench/test-*.parquet as downloaded from the two datasets.
Output: results/<model>[__tag]/general/<bench>.jsonl (one row per item, continued when the run is repeated) and <bench>.json
"""
import argparse
import glob
import io
import json
import os
import re

import numpy as np
import pandas as pd

DATA = os.environ.get("SYN_GENERAL", "general_data")          # mme/test-*.parquet and seedbench/test-*.parquet: the parquet files of the two datasets
SEED_DIMENSIONS = {1: "scene understanding", 2: "instance identity", 3: "instance attributes", 4: "instance location", 5: "instance counting",
                   6: "spatial relation", 7: "instance interaction", 8: "visual reasoning", 9: "text understanding"}
MME_PERCEPTION = ["existence", "count", "position", "color", "posters", "celebrity", "scene", "landmark", "artwork", "OCR"]
MME_COGNITION = ["commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning"]
LETTER = "Answer with the option's letter from the given choices directly."

p = argparse.ArgumentParser()
p.add_argument("--bench", choices=["mme", "seed"], required=True)
p.add_argument("--model")
p.add_argument("--n", type=int, default=200, help="seed: items per dimension (0 = all)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--max_new_tokens", type=int, default=20)
p.add_argument("--prepare", action="store_true")
args = p.parse_args()


def seed_file():
    return os.path.join(DATA, "seedbench", f"sample_image_n{args.n}_s{args.seed}.parquet")


def prepare_seed():
    files = sorted(glob.glob(os.path.join(DATA, "seedbench", "test-*.parquet")))
    assert len(files) == 273, f"{len(files)} of 273 files of SEED-Bench"
    meta = pd.concat([pd.read_parquet(f, columns=["question_id", "data_type", "question_type_id"]).assign(file=f) for f in files], ignore_index=True)
    print("SEED-Bench rows:", len(meta), "| by data_type:", meta["data_type"].value_counts().to_dict(), flush=True)
    part = meta[meta["data_type"] == "image"]
    print("image part by dimension:", part["question_type_id"].value_counts().sort_index().to_dict(), flush=True)
    assert set(part["question_type_id"]) == set(SEED_DIMENSIONS), sorted(set(part["question_type_id"]))
    part = part.assign(row=part.groupby("file").cumcount(), key=lambda t: t["file"].map(os.path.basename) + ":" + t.groupby("file").cumcount().astype(str))
    print("question ids that occur more than once in the image part:", int(part["question_id"].duplicated().sum()), "(items are told apart by file and row)", flush=True)
    rng, chosen = np.random.RandomState(args.seed), []
    for d in sorted(SEED_DIMENSIONS):
        keys = sorted(part[part["question_type_id"] == d]["key"])
        chosen += keys if args.n == 0 or len(keys) <= args.n else list(rng.choice(keys, args.n, replace=False))
    chosen = set(chosen)
    rows = []
    for f in sorted(part[part["key"].isin(chosen)]["file"].unique()):
        t = pd.read_parquet(f)
        t = t[t["data_type"] == "image"].reset_index(drop=True)
        t["key"] = os.path.basename(f) + ":" + t.index.astype(str)
        rows.append(t[t["key"].isin(chosen)])
    out = pd.concat(rows, ignore_index=True)
    assert len(out) == len(chosen) and out["image"].map(len).eq(1).all(), (len(out), len(chosen), out["image"].map(len).value_counts().to_dict())
    out["image"] = out["image"].map(lambda v: v[0]["bytes"])
    out[["key", "question_id", "question_type_id", "question", "choice_a", "choice_b", "choice_c", "choice_d", "answer", "image"]].to_parquet(seed_file())
    print("written:", seed_file(), len(out), "items | answers:", out["answer"].value_counts().to_dict(), flush=True)


def load_items():
    """[{id, group, question (as asked), answer, image (bytes), ...}]"""
    if args.bench == "mme":
        files = sorted(glob.glob(os.path.join(DATA, "mme", "test-*.parquet")))
        assert len(files) == 4, files
        t = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        assert len(t) == 2374 and set(t["category"]) == set(MME_PERCEPTION + MME_COGNITION), (len(t), sorted(set(t["category"])))
        return [{"id": f"{k}", "picture": f"{r.category}/{r.question_id}", "group": r.category, "question": r.question,
                 "answer": r.answer.strip().lower(), "image": r.image["bytes"]} for k, r in enumerate(t.itertuples())]
    if not os.path.exists(seed_file()):
        prepare_seed()
    t = pd.read_parquet(seed_file())
    return [{"id": r.key, "question_id": str(r.question_id), "group": SEED_DIMENSIONS[int(r.question_type_id)], "answer": r.answer.strip().upper(), "image": r.image,
             "question": f"{r.question}\nA. {r.choice_a}\nB. {r.choice_b}\nC. {r.choice_c}\nD. {r.choice_d}\n{LETTER}"} for r in t.itertuples()]


def read(reply):
    if args.bench == "mme":
        said = re.findall(r"\b(yes|no)\b", reply.lower())
        return said[0] if said else None
    said = re.match(r"\s*\(?([A-D])\b", reply.strip())
    return said.group(1) if said else None


def summary(rows):
    share = lambda xs: round(float(np.mean(xs) * 100), 2) if len(xs) else None      # noqa: E731
    groups = sorted({r["group"] for r in rows})
    out = {"n": len(rows), "accuracy": share([r["right"] for r in rows]), "unreadable": share([r["said"] is None for r in rows]),
           "by_group": {g: {"n": sum(r["group"] == g for r in rows), "accuracy": share([r["right"] for r in rows if r["group"] == g])} for g in groups}}
    if args.bench == "mme":          # MME's score: per subtask accuracy + accuracy+ (both questions of a picture right), each in percent
        score = {}
        for g in groups:
            part = [r for r in rows if r["group"] == g]
            pictures = {}
            for r in part:
                pictures.setdefault(r["picture"], []).append(r["right"])
            score[g] = round(float(np.mean([r["right"] for r in part]) * 100 + np.mean([all(v) for v in pictures.values()]) * 100), 2)
        out["mme_score"] = {"by_subtask": score, "perception": round(sum(score.get(g, 0) for g in MME_PERCEPTION), 2),
                            "cognition": round(sum(score.get(g, 0) for g in MME_COGNITION), 2)}
    return out


if args.prepare:
    if args.bench == "seed":
        prepare_seed()
    items = load_items()
    print(args.bench, len(items), "items | groups:", {g: sum(i["group"] == g for i in items) for g in sorted({i["group"] for i in items})})
    print("first question:\n" + items[0]["question"], "\nanswer:", items[0]["answer"])
    raise SystemExit

import torch          # noqa: E402
from PIL import Image          # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor          # noqa: E402

import vlm as vlm_          # noqa: E402
from common import out_dir, save_json          # noqa: E402

items = load_items()
import phi4          # noqa: E402  (Phi-4-reasoning-vision-15B: the repository's own code, as in embedded.py)
model = phi4.load_model(args.model) if phi4.is_phi4(args.model) else AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
if os.environ.get("SYN_ADAPTER"):
    from peft import PeftModel
    for folder_ in os.environ["SYN_ADAPTER"].split(","):
        model = PeftModel.from_pretrained(model, folder_).merge_and_unload()
    print("adapter loaded:", os.environ["SYN_ADAPTER"], flush=True)
model.eval()
processor = phi4.Processor(args.model) if phi4.is_phi4(args.model) else AutoProcessor.from_pretrained(args.model)
if not phi4.is_phi4(args.model) and vlm_.family(model) == "pixtral":
    args.batch_size = 1          # the Pixtral processor keeps every picture at its own size and cannot stack different sizes
vlm_.prepare(processor)          # models that think first are asked to answer directly
processor.tokenizer.padding_side = "left"
root = out_dir(args.model, "general")
name = args.bench + (f"_n{args.n}_s{args.seed}" if args.bench == "seed" else "")
path = os.path.join(root, name + ".jsonl")
finished = {json.loads(line)["id"] for line in open(path)} if os.path.exists(path) else set()
todo = [i for i in items if i["id"] not in finished]
print(f"{name}: {len(items)} items, {len(todo)} to do", flush=True)
for k in range(0, len(todo), args.batch_size):
    part = todo[k:k + args.batch_size]
    chats = [[{"role": "user", "content": [{"type": "image", "image": Image.open(io.BytesIO(i["image"])).convert("RGB")}, {"type": "text", "text": i["question"]}]}] for i in part]
    inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                           return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    replies = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    with open(path, "a") as f:
        for i, reply in zip(part, replies):
            said = read(reply)
            f.write(json.dumps({**{a: b for a, b in i.items() if a not in ("image", "question")}, "reply": reply, "said": said, "right": said == i["answer"]}) + "\n")
    if (k // args.batch_size) % 20 == 0:
        print(f"  {k + len(part)} of {len(todo)}", flush=True)
rows = [json.loads(line) for line in open(path)]
s = summary(rows)
print(json.dumps(s, indent=1), flush=True)
save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "params": vars(args), "summary": s}, os.path.join(root, name + ".json"))
