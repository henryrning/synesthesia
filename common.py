"""Shared helpers: model loading, next-token scoring, hidden-state reading."""
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
# font files are looked for in SYN_FONTS, in fonts/ next to this file, then in the system's font folders (Red Hat and Debian layouts)
FONT_DIRS = [os.environ.get("SYN_FONTS", ""), os.path.join(HERE, "fonts"), "/usr/share/fonts/dejavu-sans-fonts", "/usr/share/fonts/dejavu-sans-mono-fonts",
             "/usr/share/fonts/urw-base35", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/opentype/urw-base35"]


def font_file(name):
    for d in FONT_DIRS:
        if d and os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    raise FileNotFoundError(f"font file {name} not found: put it into fonts/ or set SYN_FONTS to its folder (fonts/README.md)")


def out_dir(model_id, pair):
    # SYN_TAG (set together with SYN_ADAPTER) keeps the results of an adapted model in their own folder
    tag = os.environ.get("SYN_TAG")
    d = os.path.join(HERE, "results", model_id.split("/")[-1] + (f"__{tag}" if tag else ""), pair)
    os.makedirs(d, exist_ok=True)
    return d


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    print("saved", path)


def load_model(model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"  # positions are read by index, so pads go last
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if cuda else torch.float32,
        device_map="auto" if cuda else None,
    )
    if os.environ.get("SYN_ADAPTER"):  # a trained association adapter (syn_text.py), folded into the weights
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, os.environ["SYN_ADAPTER"]).merge_and_unload()
        print("adapter loaded:", os.environ["SYN_ADAPTER"], flush=True)
    model.eval()
    if os.environ.get("SYN_READOUT"):  # run with the colour directions of an adapter changed (see change_colour_directions)
        change_colour_directions(model, os.environ["SYN_READOUT"], os.environ.get("SYN_READOUT_MODE", "remove"),
                                 [int(x) for x in os.environ.get("SYN_READOUT_LAYERS", "12").split()])
    return tok, model


def change_colour_directions(model, readout, mode="remove", at=(12,), seed=0):
    """Change the model's state, while it runs, in the directions from which an adapter's letter colours are
    read (the rows of the readout saved by syn_text.py), at the hidden states listed in `at`:
      remove   every token gets the text's average value there, so no token carries its own colour
      shuffle  the tokens' values there are exchanged at random, so a word no longer keeps one colour
      random   as remove, but in the same number of random directions (what any such change costs)
    The first token (start mark) is left alone. Tokens the model writes itself are treated as in remove
    (shuffle: left as they are). Padded batches: pads take part in the average, so use one text at a time
    or left padding with short pads."""
    weight = torch.load(readout, map_location="cpu")["weight"].float()                   # directions x hidden size
    if mode == "random":
        weight = torch.randn(weight.shape, generator=torch.Generator().manual_seed(seed))
    basis = torch.linalg.qr(weight.T).Q                                                  # hidden size x directions
    layers = getattr(model.model, "layers", None) or model.model.language_model.layers
    mixer = torch.Generator().manual_seed(seed)
    average = {}

    def change(layer):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            q = basis.to(h.device)
            part = h.float() @ q                                                         # batch x tokens x directions
            if h.shape[1] > 1:
                average[layer] = part[:, 1:].mean(1, keepdim=True)
                new = part.clone()
                if mode == "shuffle":
                    new[:, 1:] = part[:, 1 + torch.randperm(h.shape[1] - 1, generator=mixer).to(h.device)]
                else:
                    new[:, 1:] = average[layer]
            elif mode == "shuffle":
                return output
            else:
                new = average[layer].to(h.device).expand_as(part)
            h = (h.float() + (new - part) @ q.T).to(h.dtype)
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return hook

    for layer in at:        # hidden state i is the output of block i - 1
        layers[layer - 1].register_forward_hook(change(layer))
    print(f"colour directions: {mode} at {list(at)} ({readout})", flush=True)


def format_question(tok, question, chat="auto"):
    """Return (prompt, add_special_tokens). chat: auto | on | off."""
    if chat == "on" or (chat == "auto" and tok.chat_template is not None):
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True)
        return prompt, False  # the template already contains BOS
    return f"Question: {question}\nAnswer:", True


def word_token_ids(tok, words):
    """First-token ids for each word, over 'red', ' red', 'Red', ' Red'.

    An id that would count for two different words is dropped.
    """
    owner, clash = {}, set()
    for w in words:
        for v in (w, " " + w, w.capitalize(), " " + w.capitalize()):
            t = tok.encode(v, add_special_tokens=False)[0]
            if owner.setdefault(t, w) != w:
                clash.add(t)
    ids = [[t for t, o in owner.items() if o == w and t not in clash] for w in words]
    for w, i in zip(words, ids):
        assert i, f"no usable first token for '{w}'"
    return ids


@torch.no_grad()
def next_token_probs(tok, model, prompts, add_special_tokens, word_ids, batch_size=32):
    """Probability that the next token starts each word. Shape [n_prompts, n_words]."""
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=add_special_tokens).to(model.device)
        logits = model(**enc).logits
        # with several GPUs the logits can sit on a different device than the inputs
        last = (enc["attention_mask"].sum(1) - 1).to(logits.device)
        p = logits[torch.arange(len(last), device=logits.device), last].float().softmax(-1)
        out.append(torch.stack([p[:, ids].sum(1) for ids in word_ids], 1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def hidden_at(tok, model, texts, spans, batch_size=32):
    """Hidden vector at the last token of texts[i][spans[i][0]:spans[i][1]].

    Returns float32 array [n_texts, n_layers + 1, d]; index 0 is the embedding layer.
    """
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                  return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping").tolist()
        idx = []
        for off, (s, e) in zip(offsets, spans[i:i + batch_size]):
            idx.append(max(j for j, (a, b) in enumerate(off) if a < e and b > s))
        hs = model(**enc.to(model.device), output_hidden_states=True).hidden_states
        rows = torch.arange(len(idx))
        # layers can sit on different GPUs, so move each to CPU before stacking
        out.append(torch.stack([h[rows.to(h.device), idx].float().cpu() for h in hs], 1))
    return torch.cat(out).numpy()
