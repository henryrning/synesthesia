"""Run-time test of a look that is added to the image tokens only where the language model does NOT read the ink colour.

Idea (gradient projection, as used against forgetting in continual learning): the look is the change
delta = tokens(picture with the looks drawn) - tokens(black picture). ink_directions.py finds the directions of the
image-token space along which the unchanged language model's answer about the ink colour changes. Here the model is
shown   black + (delta with its part along the first k of those directions removed).
k = 0 is the whole look (should behave as the drawn picture). Nothing is trained; the model is unchanged.
k = "<k>x<s>": the same, with what is left of the look added s times as strong.

Use: SYN_INJECT="<ink_directions.pt>:<k>:<scheme>" with embedded.py / look_test.py (which call setup() and set_coded()).
"""
import inspect
import os

import torch

STATE = {"coded": None, "share_removed": []}


def remember(model):
    """Call BEFORE an adapter is folded in: keeps the unchanged vision encoder when SYN_PROJECT is set."""
    if os.environ.get("SYN_PROJECT") or os.environ.get("SYN_SPLIT") or os.environ.get("SYN_PATHWAYS"):
        import copy
        import vlm
        STATE["unchanged_vision"] = copy.deepcopy(vlm.vision(model))


def split(model):
    """SYN_SPLIT="<mode>:<scheme>": a measurement on a trained adapter, nothing is trained. With z the unchanged model's tokens
    of the black picture, z^c those of the picture with the looks drawn and z^ the adapted model's tokens of the black picture,
    the language model is shown, per token,
      along     z + the part of (z^ - z) that lies along (z^c - z)      (the adapter's move without what was not asked for)
      off       z + the rest of (z^ - z)                                (only what was not asked for)
      part<a>   z + a (z^c - z)                                         (the drawn look, part of the way; no adapter needed)
      mix<a>    z + a (z^c - z) + the rest of (z^ - z)                  (a chosen dose of the look, with the adapter's own part that is not along it)
      amp<g>    z + g (z^ - z)                                          (the adapter's whole move, g times as large)
      recode@<name>     z^c + E(z^c - z)       the drawn look with the shared edit E of shared_edit.py (its saved numbers
                                               shared_figure_<name>.pt in SYN_EDIT_DIR): the re-coded TEACHER; no adapter needed
      recodeon@<name>   z^ + E(z^ - z)         the adapter's tokens with the same edit, its own move taken as the colour difference
    Returns the scheme (embedded.py then hands over the drawn pictures with set_coded)."""
    mode, scheme = os.environ["SYN_SPLIT"].rsplit(":", 1)
    assert mode in ("along", "off") or mode.startswith(("part", "mix", "amp", "recode@", "recodeon@")), mode
    recode = None
    if mode.startswith("recode"):
        recode = torch.load(os.path.join(os.environ.get("SYN_EDIT_DIR", "syn_ceiling_tokens"), f"shared_figure_{mode.split('@', 1)[1]}.pt"))

        def edit(d):
            """shared_edit.py's edit of tokens with the colour difference d [tokens, width]."""
            th, S = recode["theta"], recode["S"].to(d.device)
            e = torch.zeros_like(d)
            if "u" in th:
                e = e + S * th["u"].to(d.device)
            if "B" in th:
                r = th["B"].shape[0]
                e = e + S * ((((d / S) @ recode["A"][:, :r].to(d.device)) / recode["RMS"][:r].to(d.device)) @ th["B"].to(d.device))
            return e
    core = model.model
    import vlm
    original, trained, unchanged = core.get_image_features, vlm.vision(model), STATE["unchanged_vision"]

    def patched(pixel_values, *a, **kw):
        if a:
            kw["image_grid_thw"] = a[0]
        adapted, sizes = vlm.features(original, pixel_values, kw)
        if STATE["coded"] is None:
            return vlm.back(adapted, sizes)
        vlm.set_vision(model, unchanged)
        try:
            plain = vlm.features(original, pixel_values, kw)[0].float()
            want = vlm.features(original, STATE["coded"].to(pixel_values.device, pixel_values.dtype), kw)[0].float() - plain
        finally:
            vlm.set_vision(model, trained)
        move = adapted.float() - plain
        if recode is not None:
            d = want if mode.startswith("recode@") else move
            e = edit(d)
            STATE["share_removed"].append(float((e ** 2).sum() / (d ** 2).sum().clamp_min(1e-9)))      # here: size of the edit / size of the colour difference
            new = plain + d + e
        elif mode.startswith("part"):
            new = plain + float(mode[4:]) * want
        elif mode.startswith("amp"):          # (12-08) amp<g>: the adapter's whole move, g times as large
            new = plain + float(mode[3:]) * move
        else:
            along = (move * want).sum(-1, keepdim=True) / (want ** 2).sum(-1, keepdim=True).clamp_min(1e-12) * want
            STATE["share_removed"].append(float((along ** 2).sum() / (move ** 2).sum().clamp_min(1e-9)))      # here: share of the move that is along
            new = plain + (along if mode == "along" else move - along + (float(mode[3:]) * want if mode.startswith("mix") else 0))
        return vlm.back(new.to(adapted.dtype), sizes)

    patched.__signature__ = inspect.signature(original)          # generate() (transformers 5) passes only the arguments named in the signature
    core.get_image_features = patched
    print(f"tokens rebuilt at run time: {mode}, scheme {scheme}", flush=True)
    return scheme


def project(model):
    """SYN_PROJECT="<ink_directions.pt>:<k>": a TRAINED look, made exact along the ink directions at inference. The image
    tokens are those of the model with its adapter, except that their part along the first k ink directions is taken
    from the unchanged vision encoder (two encoder passes per picture; a fixed mechanism, nothing is trained here)."""
    file, k = os.environ["SYN_PROJECT"].rsplit(":", 1)
    U = torch.load(file)["directions"][:int(k)].to(model.device, torch.float32)
    core = model.model
    import vlm
    original, trained, unchanged = core.get_image_features, vlm.vision(model), STATE["unchanged_vision"]

    def patched(pixel_values, *a, **kw):
        if a:
            kw["image_grid_thw"] = a[0]
        adapted, sizes = vlm.features(original, pixel_values, kw)
        vlm.set_vision(model, unchanged)
        try:
            plain, _ = vlm.features(original, pixel_values, kw)
        finally:
            vlm.set_vision(model, trained)
        delta = adapted.float() - plain.float()
        return vlm.back((adapted.float() - (delta @ U.T) @ U).to(torch.bfloat16), sizes)

    patched.__signature__ = inspect.signature(original)          # generate() (transformers 5) passes only the arguments named in the signature
    core.get_image_features = patched
    print(f"trained look, its part along {int(k)} ink directions taken from the unchanged encoder", flush=True)


def pathways(model):
    """SYN_PATHWAYS="<k>[:<last layer>]" (together with SYN_ADAPTER): TWO VISUAL PATHWAYS at inference; nothing is trained here.
    The picture goes through both vision encoders, the unchanged one and the one with the adapter folded in. The language
    model runs on the adapter's image tokens, but after every read layer l (32 < l <= last layer, default the last layer of the
    model) the states at the image positions are, inside the naming subspace U_l, those of the run on the unchanged encoder's tokens:
        h  <-  h - P_l (h - h_l^unchanged)
    What the model names comes from the unchanged encoder, everything else from the adapter (sep_test.py, test C).
    U_l = the first k principal directions (not centred) of (coloured - black) at the digits' middles in the UNCHANGED model,
    on the 80 training scenes of train_scenes.py (as sep_test.py --est_task train and align_train.py --naming_k); the scheme
    of the colours is SYN_PATHWAYS_SCHEME (default id9_basic). No question and no task data are used.
    Every call of the model with a picture costs two runs (the unchanged encoder's first)."""
    import looks as looks_
    import train_scenes
    import vlm
    from transformers import AutoProcessor
    k, _, last = os.environ["SYN_PATHWAYS"].partition(":")
    whole = k == "all"          # "all": no subspace - after every read layer the image positions are the unchanged encoder's run entirely
    scheme = looks_.LOOKS[os.environ.get("SYN_PATHWAYS_SCHEME", "id9_basic")]
    lm = vlm.base(model).model.language_model
    image_id = vlm.base(model).config.image_token_id
    layers = list(range(33, (int(last) if last else len(lm.layers)) + 1))
    trained, unchanged = vlm.vision(model), STATE["unchanged_vision"]
    original, side = model.forward, vlm.grid(model)

    def read(call, at):
        """The states at the image positions after every read layer, for one run."""
        kept, handles = {}, []
        for l in layers:
            def hook(_m, _i, out, l=l):
                h = out[0] if isinstance(out, tuple) else out
                kept[l] = h[at.to(h.device)].clone()
            handles.append(lm.layers[l - 1].register_forward_hook(hook))
        try:
            with torch.no_grad():
                call()
        finally:
            for h_ in handles:
                h_.remove()
        return kept

    # ---- the naming subspaces, in the unchanged model
    processor = AutoProcessor.from_pretrained(model.config._name_or_path)
    vlm.prepare(processor)
    parts = {l: [] for l in layers}
    vlm.set_vision(model, unchanged)
    try:
        for i in range(0, 0 if whole else 80, 4):
            scenes = [train_scenes.scene(f"naming {j}") for j in range(i, i + 4)]
            got = []
            for pictures in ([train_scenes.picture(s) for s in scenes], [train_scenes.picture(s, scheme) for s in scenes]):
                chats = [[{"role": "user", "content": [{"type": "image", "image": im}]}] for im in pictures]
                inputs = processor.apply_chat_template(chats, add_generation_prompt=False, tokenize=True, return_dict=True, padding=True,
                                                       return_tensors="pt").to(model.device, dtype=torch.bfloat16)
                got.append(read(lambda: original(**inputs), inputs["input_ids"] == image_id))
            where = [b * side * side + c for b, s in enumerate(scenes) for c in train_scenes.middle_cells(s, side)]
            for l in layers:
                parts[l].append((got[1][l].float() - got[0][l].float())[where].cpu())
    finally:
        vlm.set_vision(model, trained)
    U = {}
    for l in ([] if whole else layers):
        X = torch.cat(parts[l]).cuda()
        U[l] = torch.linalg.svd(X, full_matrices=False).Vh[:int(k)].contiguous()
        if l in (layers[0], layers[-1]):
            print(f"naming subspace, layer {l}: {len(X)} digits, {int(k)} directions hold {float(((X @ U[l].T) ** 2).sum() / (X ** 2).sum()):.2f} of the digits' colour difference", flush=True)
    del parts
    busy, runs = [False], [0]          # runs: how many calls went through both pathways (truth_test.py prints it)

    def forward(*a, **kw):
        if kw.get("mm_encoder_outputs"):
            raise RuntimeError("two visual pathways: the picture arrived already encoded, the unchanged encoder cannot be run")
        if busy[0] or kw.get("pixel_values") is None or kw.get("input_ids") is None:          # later steps of generate(): no picture
            return original(*a, **kw)
        busy[0] = True
        runs[0] += 1
        try:
            at = kw["input_ids"] == image_id
            vlm.set_vision(model, unchanged)
            try:          # the unchanged encoder's run; it must not fill the cache that generate() hands over
                rest = {n: v for n, v in kw.items() if n not in ("cache", "past_key_values")}
                plain = read(lambda: original(*a, **{**rest, "use_cache": False}), at)
            finally:
                vlm.set_vision(model, trained)
            handles = []
            for l in layers:
                def hook(_m, _i, out, l=l):
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] == at.shape[1]:
                        m = at.to(h.device)
                        if whole:
                            h[m] = plain[l].to(h.device, h.dtype)
                        else:
                            now, u = h[m].float(), U[l].to(h.device)
                            h[m] = (now - ((now - plain[l].to(h.device).float()) @ u.T) @ u).to(h.dtype)
                    return out
                handles.append(lm.layers[l - 1].register_forward_hook(hook))
            try:
                return original(*a, **kw)
            finally:
                for h_ in handles:
                    h_.remove()
        finally:
            busy[0] = False

    # generate() (transformers 5) reads this signature. With "mm_encoder_outputs" in it, generate() encodes the picture itself
    # (with the adapter's encoder) and hands over the result in place of the pixels, so the unchanged encoder could not be run:
    # the name is left out, and the first step of generate() arrives here with the pixels like any other call.
    named = inspect.signature(original)
    forward.__signature__ = named.replace(parameters=[v for n, v in named.parameters.items() if n != "mm_encoder_outputs"])
    model.forward = forward
    STATE["pathway_runs"] = runs
    print(f"two visual pathways: {'in all directions' if whole else f'inside {int(k)} naming directions'} the image positions of layers {layers[0]}-{layers[-1]} come from the unchanged encoder", flush=True)


def setup(model):
    """Returns the scheme whose look is injected, or None when SYN_INJECT is not set."""
    if os.environ.get("SYN_PATHWAYS"):
        pathways(model)
        return None
    if os.environ.get("SYN_PROJECT"):
        project(model)
        return None
    if os.environ.get("SYN_SPLIT"):
        return split(model)
    spec = os.environ.get("SYN_INJECT")
    if not spec:
        return None
    file, k, scheme = spec.rsplit(":", 2)
    saved = torch.load(file)
    shrink = None
    k, times = (k.split("x") + ["1"])[:2]          # "<k>x<s>": what is left of the look after the removal is added s times as strong
    times = float(times)
    if k.startswith("soft"):
        # Soft version (a quadratic penalty weighted by how strongly each direction moves the ink answer, as a Fisher-weighted
        # trust region would give): along direction i the look is shrunk by s_i^2 / (s_i^2 + tau^2), tau = the strength of
        # direction number k. Strong directions are removed almost entirely, weak ones hardly at all; no hard cut.
        k = int(k[4:])
        strength = saved["strength"].float()
        shrink = (strength ** 2 / (strength ** 2 + strength[k - 1] ** 2)).to(model.device)
        U = saved["directions"].to(model.device, torch.float32)
    else:
        k = int(k)
        U = saved["directions"][:k].to(model.device, torch.float32)        # [k, size], orthonormal rows
    core = model.model
    original = core.get_image_features

    import vlm

    def patched(pixel_values, *a, **kw):
        if a:
            kw["image_grid_thw"] = a[0]
        plain, sizes = vlm.features(original, pixel_values, kw)
        if STATE["coded"] is None:
            return vlm.back(plain, sizes)
        delta = (vlm.features(original, STATE["coded"].to(pixel_values.device, pixel_values.dtype), kw)[0] - plain).float()
        if k:
            along = ((delta @ U.T) * shrink) @ U if shrink is not None else (delta @ U.T) @ U
            STATE["share_removed"].append(float((along ** 2).sum() / (delta ** 2).sum().clamp_min(1e-9)))
            delta = delta - along
        return vlm.back((plain.float() + times * delta).to(plain.dtype), sizes)

    patched.__signature__ = inspect.signature(original)          # generate() (transformers 5) passes only the arguments named in the signature
    core.get_image_features = patched
    print(f"look injected at run time: scheme {scheme}, {k} ink directions protected" + (" (soft)" if shrink is not None else ""), flush=True)
    return scheme


def set_coded(processor, images):
    kw = {}
    if type(processor.image_processor).__name__.startswith("Pixtral"):          # (12-08) as vlm.pixels and the chat: sides are multiples of patch x merge (512 -> 532);
        kw["patch_size"] = processor.patch_size * processor.spatial_merge_size   # without it the coded pictures were 518 px and the rebuild stopped on Ministral (job 25063409)
    STATE["coded"] = processor.image_processor(images=images, return_tensors="pt", **kw)["pixel_values"]
