"""Run-time test of a look that is added to the image tokens only where the language model does NOT read the ink colour.

Idea (gradient projection, as used against forgetting in continual learning): the look is the change
delta = tokens(picture with the looks drawn) - tokens(black picture). ink_directions.py finds the directions of the
image-token space along which the unchanged language model's answer about the ink colour changes. Here the model is
shown   black + (delta with its part along the first k of those directions removed).
k = 0 is the whole look (should behave as the drawn picture). Nothing is trained; the model is unchanged.

Use: SYN_INJECT="<ink_directions.pt>:<k>:<scheme>" with embedded.py / look_test.py (which call setup() and set_coded()).
"""
import os

import torch

STATE = {"coded": None, "share_removed": []}


def remember(model):
    """Call BEFORE an adapter is folded in: keeps the unchanged vision encoder when SYN_PROJECT is set."""
    if os.environ.get("SYN_PROJECT") or os.environ.get("SYN_SPLIT"):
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
    Returns the scheme (embedded.py then hands over the drawn pictures with set_coded)."""
    mode, scheme = os.environ["SYN_SPLIT"].rsplit(":", 1)
    assert mode in ("along", "off") or mode.startswith("part"), mode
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
        if mode.startswith("part"):
            new = plain + float(mode[4:]) * want
        else:
            along = (move * want).sum(-1, keepdim=True) / (want ** 2).sum(-1, keepdim=True).clamp_min(1e-12) * want
            STATE["share_removed"].append(float((along ** 2).sum() / (move ** 2).sum().clamp_min(1e-9)))      # here: share of the move that is along
            new = plain + (along if mode == "along" else move - along)
        return vlm.back(new.to(adapted.dtype), sizes)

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

    core.get_image_features = patched
    print(f"trained look, its part along {int(k)} ink directions taken from the unchanged encoder", flush=True)


def setup(model):
    """Returns the scheme whose look is injected, or None when SYN_INJECT is not set."""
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
        return vlm.back((plain.float() + delta).to(plain.dtype), sizes)

    core.get_image_features = patched
    print(f"look injected at run time: scheme {scheme}, {k} ink directions protected" + (" (soft)" if shrink is not None else ""), flush=True)
    return scheme


def set_coded(processor, images):
    STATE["coded"] = processor.image_processor(images=images, return_tensors="pt")["pixel_values"]
