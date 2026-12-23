"""Task fine-tuning baseline (12-18).

One adapter per task and symbol set, trained with the task's answers:
  loss = cross-entropy of the right answer, given the black picture and the benchmark's question (the reply starts with the answer:
  the template's direct-answer form, as in the ink stage of align_train.py).
LoRA on the language model AND the vision encoder (attention + feed-forward layers of both; --vision_only: the vision encoder alone, the place
of the synesthesia adapter; --lm_only: the language model alone, vision encoder and projector frozen = the usual place of a VLM's task
fine-tuning and the setting of the reported baseline since 12-22 00:32, see jobs/sft.sbatch). Otherwise as the synesthesia adapter: alpha = 2 x rank, no dropout, AdamW without
weight decay, 50 steps up then linearly down to 5%, gradient norm 1.0, 4 pictures a step; rank, learning rate and steps of the model's recipe.

No ink stage (12-18). The training items are as many as the synesthesia adapter's pictures and every one is used once: 4,500 steps x 4.
Training items: new items of the FINAL benchmark's generator (12-21: embedded.py --model export with the options of jobs/bench_flags.sh and
jobs/export_benchmark.sh: tally --tally_ask both, trail --trail_ask moves, compose --compose_ask mix --compose_out_share 0.6 --compose_inside 2 7
--compose_lures), half easy and half hard (--kinds 3), seeds 11+ (easy) and 111+ (hard): test uses 0 and 2, dev 1.
The pool of a run holds steps x batch_size + held items: 4,500 steps -> 31 chunks a level, 8,000 steps -> 54 (the first chunks of the same pool).
An item whose question and symbol places equal a test item's is left out. The last --held items are not trained on: the check.

  python task_ft.py --model Qwen/Qwen3.5-4B --tag _FTLfigure --task figure --set letters --rank 64 --steps 4500 --resume
Writes results/<model>/distil/adapter<tag>/ (adapter, progress.json, training.json), read by the benchmark cells like every adapter.
"""
import argparse
import json
import os
import random
import subprocess
import sys


p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--task", required=True, choices=["figure", "path", "compose", "trail", "tally"])
p.add_argument("--set", required=True, choices=["letters", "digits"])
p.add_argument("--steps", type=int, default=4500)
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--n_chunk", type=int, default=300, help="items of one export call (one seed)")
p.add_argument("--chunks", type=int, default=None,
               help="export calls per level: the pool holds 2 x chunks x n_chunk items. Default: the smallest number that gives steps x batch_size DIFFERENT training "
                    "items and the held ones (4,500 steps: 2 x 31 x 300 = 18,600; 8,000 steps: 2 x 54 x 300 = 32,400): the number of pictures the synesthesia adapter "
                    "of the model is trained on, every one of its scenes being new (12-18)")
p.add_argument("--print_exports", action="store_true", help="print one line per chunk: <marker file> <folder> <command> (for logs/ft_export.sh), nothing else is done")
p.add_argument("--export_missing", action="store_true", help="export the chunks that are missing in this call (all at once: small tests only); otherwise a missing chunk ends the run")
p.add_argument("--held", type=int, default=100, help="items of the pool that are not trained on (the check)")
p.add_argument("--data", default="ft_data_v5",          # (12-21) the final benchmark's items
               help="folder of the training pools")
p.add_argument("--test_root", default="hf_dataset_v5", help="the exported test split: an item equal to one of its items is left out of the pool")
p.add_argument("--save_every", type=int, default=50)
p.add_argument("--resume", action="store_true")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lm_only", action="store_true",
               help="LoRA on the language model's attention and feed-forward layers alone; the vision encoder and the projector stay frozen. The usual place of "
                    "a VLM's task fine-tuning (LLaVA-1.5's and InternVL's LoRA scripts; Zhou et al., Findings of ACL 2024). The reported baseline (12-22).")
p.add_argument("--vision_only", action="store_true",
               help="LoRA on the vision encoder alone. Default (12-18): the usual task fine-tuning - LoRA on the language model's "
                    "attention and feed-forward layers AND on the vision encoder's, the same rank and learning rate for both")
p.add_argument("--export_only", action="store_true", help="write the training items and leave (no model is loaded)")
p.add_argument("--stop_after", type=int, default=None, help="(a test of --resume) leave after the checkpoint of this step is written")
p.add_argument("--log_every", type=int, default=50, help="print the mean loss every this many steps")
args = p.parse_args()
if args.chunks is None:
    args.chunks = -(-(args.steps * args.batch_size + args.held) // (2 * args.n_chunk))

# ---------------------------------------------------------------- the training items
FLAGS = {"figure": "--open --figures square triangle diamond cross circle rectangle --figures_name 6h --figure_variants rectangle=r31 diamond=dfill13 --whole_symbols",
         "path": "--task path --grid 7", "tally": "--task tally --grid 7",
         "compose": "--task compose --grid 9 --grid 7 --frame rows", "trail": "--task trail --grid 9 --grid 7 --frame rows"}          # BA of jobs/bench_flags.sh
ASK = {"tally": " --tally_ask both", "trail": " --trail_ask moves",          # the final benchmark's questions (jobs/export_benchmark.sh, the cells of jobs/bench.sbatch)
       "compose": " --compose_ask mix --compose_out_share 0.6 --compose_inside 2 7 --compose_lures"}


def export_call(level, seed):
    ink = "data/ink_pairs_v3_trail_letters.json" if (args.task, args.set) == ("trail", "letters") else "data/ink_pairs_v3.json"
    sa = "--set letters" if args.set == "letters" else "--set digits9" + (" --trail_way 2 5 6 9" if args.task == "trail" else "")
    cmd = (f"{sys.executable} embedded.py --model export {FLAGS[args.task]} {sa} --min_ink 0.6 --ink_table {ink} --even_pairs --n_items {args.n_chunk} --seed {seed}"
           + (" --kinds 3" if level == "hard" else "") + " --split train --symbols 48 --answer_only --colour black" + ASK.get(args.task, ""))
    root = os.path.join(args.data, args.set, args.task, f"{level}_s{seed}")
    return cmd, root


def pool():
    """The training pool; missing chunks are exported first (all at once, one process each)."""
    calls = [(lv, s0 + k) + export_call(lv, s0 + k) for lv, s0 in (("easy", 11), ("hard", 111)) for k in range(args.chunks)]
    items_of = lambda root: os.path.join(root, args.task, "train", "items.jsonl")          # noqa: E731
    if args.print_exports:
        for lv, s, cmd, root in calls:
            print(items_of(root) + ".ok", root, cmd.split(" ", 1)[1])          # without the interpreter
        sys.exit(0)
    todo = [c for c in calls if not os.path.exists(items_of(c[3]) + ".ok")]
    if todo and not args.export_missing:
        raise SystemExit(f"training pool not complete: {len(todo)} of {len(calls)} chunks missing (logs/ft_export.sh writes them)")
    running = []
    for lv, s, cmd, root in todo:
        os.makedirs(root, exist_ok=True)
        env = {**os.environ, "OUT": root, "SYN_SMOOTH": "4", "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""}
        for k_ in ("SYN_ADAPTER", "SYN_TAG", "SYN_THINK", "SYN_FONT"):
            env.pop(k_, None)
        running.append((root, subprocess.Popen(cmd.split(), env=env, stdout=open(os.path.join(root, "export.log"), "w"), stderr=subprocess.STDOUT)))
    for root, proc in running:
        if proc.wait() != 0 or not os.path.exists(items_of(root)):
            raise SystemExit(f"export failed: {root}/export.log")
        open(items_of(root) + ".ok", "w").close()
    if running:
        print("exported", len(running), "chunks", flush=True)
    test = set()
    for lv in ("easy", "hard"):
        f = f"{args.test_root}/{args.set}/{lv}/{args.task}/test/items.jsonl"
        test |= {(i["question"], json.dumps(i["symbols"])) for i in map(json.loads, open(f))}
    out, same = [], 0
    for lv, s, cmd, root in calls:
        for i in map(json.loads, open(items_of(root))):
            if (i["question"], json.dumps(i["symbols"])) in test:
                same += 1
                continue
            out.append({"image": os.path.join(root, args.task, "train", i["image"].format(variant="plain")), "question": i["question"], "answer": str(i["answer"]), "level": lv})
    assert all(os.path.exists(o["image"]) for o in out[:5] + out[-5:]), out[0]["image"]
    print(f"training pool: {len(out)} items ({same} equal to a test item left out)", flush=True)
    return out, same


POOL, SAME = pool()
random.Random(f"pool {args.seed}").shuffle(POOL)
HELD, TRAIN = POOL[:args.held], POOL[args.held:]
if args.export_only:
    print("answers:", sorted({o["answer"] for o in POOL}), "| example:", POOL[0]["question"], "->", POOL[0]["answer"])
    sys.exit(0)

# ---------------------------------------------------------------- the model and its adapter (as align_train.py)
import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model                # noqa: E402
from PIL import Image                                                 # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor   # noqa: E402

from common import out_dir, save_json                                 # noqa: E402
import vlm                                                            # noqa: E402

torch.manual_seed(args.seed)          # (12-22 13:47) the adapter's first weights are drawn from the run's seed (before, they differed from run to run)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
processor = AutoProcessor.from_pretrained(args.model)
vlm.prepare(processor)          # the direct-answer form of the template: the reply starts with the answer
processor.tokenizer.padding_side = "left"
folder = os.path.join(out_dir(args.model, "distil"), f"adapter{args.tag}")
os.makedirs(folder, exist_ok=True)
state_file = os.path.join(folder, "progress.json")
done = json.load(open(state_file))["steps"] if args.resume and os.path.exists(state_file) else 0
if done:
    model = PeftModel.from_pretrained(model, folder, is_trainable=True)
    print("continued from step", done, flush=True)
else:
    # the language model's layers: its attention (self_attn q / k / v / o; Qwen3.5 and 3.6 also have layers with linear_attn: in_proj_qkv, out_proj) and its feed-forward layers
    LM = r".*language_model\.(model\.)?layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|out_proj)|mlp\.(gate_proj|up_proj|down_proj))"
    assert not (args.vision_only and args.lm_only)
    targets = vlm.lora_targets(model, True) if args.vision_only else LM if args.lm_only else f"(?:{vlm.lora_targets(model, True)})|(?:{LM})"
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, bias="none", target_modules=targets))
    names_ = [n_ for n_, _ in model.named_parameters() if "lora_A" in n_]
    print("adapted layers: vision", sum("language_model" not in n_ for n_ in names_), "| language model", sum("language_model" in n_ for n_ in names_), flush=True)
    assert args.vision_only or any("language_model" in n_ for n_ in names_), "no language-model layer matched"
    assert not args.lm_only or all("language_model" in n_ for n_ in names_), "a layer outside the language model matched"
weights = [w for w in model.parameters() if w.requires_grad]
for w in weights:
    w.data = w.data.float()
print("trainable weights:", sum(w.numel() for w in weights), flush=True)
optimiser = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.0)
OPT = os.path.join(folder, "optimiser.pt")          # (12-22) the optimiser's moments belong to a checkpoint: a continued run with new ones moves every weight by about the learning rate in its first steps
if done and os.path.exists(OPT):
    optimiser.load_state_dict(torch.load(OPT, map_location="cpu"))          # load_state_dict moves each moment to its weight's card
    print("optimiser state loaded", flush=True)
device = model.get_input_embeddings().weight.device
PAD = processor.tokenizer.pad_token_id if processor.tokenizer.pad_token_id is not None else 0


def end_ids():
    """(12-22 12:23) The token that the chat template writes right after an assistant's answer (the end of its turn: <|im_end|> for Qwen and InternVL,
    <turn|> for Gemma 4). It follows the answer in the target, so the fine-tuned model ends its reply after the answer. Without it (the runs before
    12-22 12:23) the model wrote the answer and went on writing answers to the cap of new tokens, and no answer could be read from the reply."""
    mark = "QZXQ"
    chat = [{"role": "user", "content": [{"type": "text", "text": "x"}]}, {"role": "assistant", "content": [{"type": "text", "text": mark}]}]
    text = processor.apply_chat_template(chat, add_generation_prompt=False, tokenize=False)
    ids = processor.tokenizer(text.rsplit(mark, 1)[1], add_special_tokens=False)["input_ids"][:1]
    g_ = model.generation_config.eos_token_id
    stops = ({processor.tokenizer.eos_token_id, processor.tokenizer.pad_token_id} | set(g_ if isinstance(g_, (list, tuple)) else [g_])) - {None}          # where embedded.py ends a reply (its ENDS_)
    assert ids and ids[0] in stops, f"the token after an answer {ids} is not one that ends a reply {sorted(stops)}"
    return ids


END = end_ids()
print("end of the answer:", repr(processor.tokenizer.decode(END)), END, flush=True)
if done:          # a checkpoint trained without the end token is not continued with it
    assert json.load(open(state_file)).get("answer_end") == END, "the checkpoint was trained with another end of the answer"


def inputs_of(items):
    """Prompt (picture + question, generation prompt) followed by the answer's tokens and the token that ends the turn; labels only on these."""
    chats = [[{"role": "user", "content": [{"type": "image", "image": Image.open(o["image"]).convert("RGB")}, {"type": "text", "text": o["question"]}]}] for o in items]
    x = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True, return_tensors="pt")
    ans = [processor.tokenizer(o["answer"], add_special_tokens=False)["input_ids"] + END for o in items]
    n = max(len(a) for a in ans)
    a_ids = torch.tensor([a + [PAD] * (n - len(a)) for a in ans])
    a_on = torch.tensor([[1] * len(a) + [0] * (n - len(a)) for a in ans])
    labels = torch.cat([torch.full_like(x["input_ids"], -100), torch.where(a_on.bool(), a_ids, torch.full_like(a_ids, -100))], 1)
    for k_ in list(x.keys()):          # further per-token inputs of a processor (token types): zeros on the answer's places
        if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(x[k_]) and x[k_].shape == x["input_ids"].shape and not x[k_].is_floating_point():
            x[k_] = torch.cat([x[k_], torch.zeros_like(a_ids).to(x[k_].dtype)], 1)
    x["input_ids"] = torch.cat([x["input_ids"], a_ids], 1)
    x["attention_mask"] = torch.cat([x["attention_mask"], a_on.to(x["attention_mask"].dtype)], 1)
    return x.to(device, dtype=torch.bfloat16), labels.to(device)


def check():
    """The held-out items: mean loss and the share of items whose answer tokens are all the most probable ones."""
    model.eval()
    loss, right, shown = [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(0, len(HELD), args.batch_size):
            x, labels = inputs_of(HELD[k:k + args.batch_size])
            out = model(**x, labels=labels)
            loss.append(float(out.loss))
            top = out.logits[:, :-1].argmax(-1).to(labels.device)
            on = labels[:, 1:] != -100
            right += [bool((top[b][on[b]] == labels[b, 1:][on[b]]).all()) for b in range(len(top))]
            if k == 0:          # the first items: the most probable token at each place of the answer | the answer
                shown = [processor.tokenizer.decode(top[b][on[b]]) + " | " + HELD[b]["answer"] for b in range(len(top))]
    model.train()
    return {"held_out_loss": float(np.mean(loss)), "held_out_right": float(np.mean(right)), "first_items": shown}


def save(step):
    """The adapter and the step it stands at. The files are written beside the old ones and then moved over them (a job that ends during the
    writing leaves the last complete checkpoint)."""
    tmp = os.path.join(folder, "ckpt_tmp")
    model.save_pretrained(tmp)
    torch.save(optimiser.state_dict(), os.path.join(tmp, "optimiser.pt"))
    for f_ in os.listdir(tmp):
        os.replace(os.path.join(tmp, f_), os.path.join(folder, f_))
    save_json({"steps": step, "answer_end": END}, state_file)


before = check() if not done else None
print("before:", before, flush=True)
if done:          # (12-22) the continued model on the held-out items: must be where the run stood at its checkpoint
    print(f"at step {done} (continued):", check(), flush=True)
model.train()
per_epoch = len(TRAIN) // args.batch_size
print(f"{len(TRAIN)} training items, {per_epoch} steps an epoch, {args.steps} steps", flush=True)
log = []
import time as time_          # noqa: E402
t_log = time_.time()
for step in range(done + 1, args.steps + 1):
    epoch, k = divmod(step - 1, per_epoch)
    order = list(range(len(TRAIN)))
    random.Random(f"order {args.seed} {epoch}").shuffle(order)
    items = [TRAIN[j] for j in order[k * args.batch_size:(k + 1) * args.batch_size]]
    for g in optimiser.param_groups:          # rises over 50 steps, then falls linearly to 5% (a function of the step, so a run can be continued)
        g["lr"] = args.lr * min(1.0, step / 50) * max(0.05, 1 - (step - 1) / args.steps)
    x, labels = inputs_of(items)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**x, labels=labels).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    optimiser.step()
    optimiser.zero_grad()
    log.append(float(loss.detach()))
    if step % args.log_every == 0:
        print(f"step {step}: loss {np.mean(log[-args.log_every:]):.4f} | {(time_.time() - t_log) / min(args.log_every, len(log)):.2f} s a step | peak card memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
        t_log = time_.time()
    if step % 500 == 0:
        print(f"step {step}: {check()}", flush=True)
    if step % args.save_every == 0 and step < args.steps:
        save(step)
        if args.stop_after == step:
            print(f"stopped after step {step} (--stop_after):", check(), flush=True)
            sys.exit(0)
save(args.steps)
if os.path.exists(OPT):
    os.remove(OPT)          # the finished adapter is kept without the optimiser's state
after = check()
print("after:", after, flush=True)
save_json({"model": args.model, "params": vars(args), "kind": "task fine-tuning (answer cross-entropy), LoRA on " + ("the vision encoder" if args.vision_only else "the language model" if args.lm_only else "the vision encoder and the language model"), "train_items": len(TRAIN), "held_items": len(HELD),
           "equal_to_test_left_out": SAME, "answer_end": processor.tokenizer.decode(END), "before": before, "after": after, "loss_last_50": float(np.mean(log[-50:])) if log else None}, os.path.join(folder, "training.json"))
