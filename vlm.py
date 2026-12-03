"""The places where the vision-language models differ: where the vision encoder sits, how its layers are named, and how a
batch of pictures becomes image tokens (what the language model reads).

  Gemma 3       model.model.vision_tower (SigLIP); every picture is resized to 896 x 896 -> 256 tokens (16 x 16)
  Qwen2.5-VL    model.model.visual (its own ViT); the number of tokens follows the picture size, so here every picture is
                first resized to 512 x 512 (the size of all benchmark pictures) -> 504 x 504 inside -> 324 tokens (18 x 18)
  Qwen3.5 / 3.6 / 3.8   model.model.visual as well (patch 16, merged 2 x 2): 512 x 512 -> 256 tokens (16 x 16). Needs
                transformers 5, where get_image_features returns an object whose pooler_output holds the tokens of each
                picture. These models think before they answer unless told not to: prepare() turns that off.
  Mistral 3 (Ministral 3, Mistral Small 3.x)   model.model.vision_tower is a Pixtral encoder (patch 14, merged 2 x 2 by the
                projector): a 512 x 512 picture is resized to 532 x 532 -> 361 tokens (19 x 19). transformers 5 as for Qwen3.5.
"""
import torch

SIDE = 512


def base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def family(model):
    core = base(model).model
    if hasattr(core, "visual"):
        return "qwen"
    return "pixtral" if type(core.vision_tower).__name__.startswith("Pixtral") or "Pixtral" in type(getattr(core.vision_tower, "base_model", core.vision_tower)).__name__ else "gemma"


def vision(model):
    core = base(model).model
    return core.visual if family(model) == "qwen" else core.vision_tower


def set_vision(model, module):
    core = base(model).model
    if family(model) == "qwen":
        core.visual = module
    else:
        core.vision_tower = module


def vision_device(model):
    return next(vision(model).parameters()).device


def lora_targets(model, mlp):
    """Regular expression of the layers that get an adapter: the attention layers of the vision encoder's blocks, with
    mlp also their feed-forward layers. The projector / merger after the blocks is left as it is."""
    if family(model) == "qwen":
        feed_forward = r"|mlp\.linear_fc1|mlp\.linear_fc2" if hasattr(vision(model).blocks[0].mlp, "linear_fc1") else r"|mlp\.gate_proj|mlp\.up_proj|mlp\.down_proj"
        return r".*visual\.blocks\.\d+\.(attn\.qkv|attn\.proj" + (feed_forward if mlp else "") + ")"
    if family(model) == "pixtral":
        return r".*vision_tower\.transformer\.layers\.\d+\.(attention\.(q_proj|k_proj|v_proj|o_proj)" + (r"|feed_forward\.(gate_proj|up_proj|down_proj)" if mlp else "") + ")"
    return r".*vision_tower.*\.(q_proj|k_proj|v_proj|out_proj" + ("|fc1|fc2" if mlp else "") + ")"


def grid(model):
    """Image tokens per side for a 512 x 512 picture."""
    if family(model) == "pixtral":
        return -(-SIDE // (vision(model).config.patch_size * base(model).config.spatial_merge_size))      # the picture is enlarged to the next multiple of 28: 19
    if family(model) == "qwen":
        c = vision(model).config
        return SIDE // (c.patch_size * c.spatial_merge_size)          # Qwen2.5-VL: 512 // 28 = 18; Qwen3.5 and later: 512 // 32 = 16
    return 16


def pixels(model, processor, images):
    """The encoder's input for a list of pictures (for Qwen: the patches and the grid of every picture)."""
    device = vision_device(model)
    if family(model) == "qwen":
        out = processor.image_processor(images=[im.convert("RGB").resize((SIDE, SIDE)) for im in images], return_tensors="pt")
        return out["pixel_values"].to(device, dtype=torch.bfloat16), out["image_grid_thw"].to(device)
    if family(model) == "pixtral":
        # as the processor does for a chat: sides are multiples of patch size x merge size (28), so 512 -> 532;
        # pictures of another shape (photographs) are made square first, as for the other models
        out = processor.image_processor(images=[im.convert("RGB").resize((SIDE, SIDE)) for im in images], return_tensors="pt",
                                        patch_size=processor.patch_size * processor.spatial_merge_size)
        return out["pixel_values"].to(device, dtype=torch.bfloat16), torch.as_tensor(out["image_sizes"]).to(device)
    return processor.image_processor(images=images, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)


def tokens(model, px):
    """Image tokens [pictures, tokens per picture, width], float32, with gradient when the encoder has trainable weights."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if family(model) == "qwen":
            out = model.get_image_features(px[0], px[1])
            return torch.stack(list(getattr(out, "pooler_output", out))).float()
        if family(model) == "pixtral":
            return torch.stack(list(model.get_image_features(px[0], image_sizes=px[1]).pooler_output)).float()
        out = model.get_image_features(px)
        return getattr(out, "pooler_output", out).float()          # transformers 5 returns an object here as well


def lm_layers(model):
    """The layers of the language model, first to last."""
    lm = base(model).model.language_model
    return lm.layers if hasattr(lm, "layers") else lm.model.layers


def image_positions(model, inputs):
    """[chats, positions] True where the processor's output for a batch of chats holds an image token."""
    config = base(model).config
    return inputs["input_ids"] == (config.image_token_id if getattr(config, "image_token_id", None) is not None else config.image_token_index)


def at_layer(model, k, fn):
    """From now on, until the returned handle is removed, fn is called in every pass with the language model's states
    [chats, positions, width] after its layer k (k = 0: the states its first layer receives, where the image positions hold
    the image tokens). What fn returns, if anything, takes the place of these states."""
    blocks = lm_layers(model)
    if k == 0:
        def before(module, args, kwargs):
            new = fn(args[0] if args else kwargs["hidden_states"])
            if new is not None:
                return ((new,) + tuple(args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": new})
        return blocks[0].register_forward_pre_hook(before, with_kwargs=True)

    def after(module, args, out):
        several = isinstance(out, (tuple, list))
        new = fn(out[0] if several else out)
        if new is not None:
            return (new,) + tuple(out[1:]) if several else new
    return blocks[k - 1].register_forward_hook(after)


class Reached(Exception):
    """Raised inside states() once the deepest wanted layer has run: the layers after it are not needed."""


def states(model, inputs, layers):
    """The language model's states at the image positions after each of `layers` (see at_layer), for the processor's output
    for a batch of chats with one picture each: {layer: [chats, image tokens, width]}, float32, with gradient when the encoder
    has trainable weights. The language model is run up to the deepest of these layers only.
    The image tokens stand before the text of a chat and are not reached by what follows them, so these states are the same
    whatever is asked about the picture (deep_test.py measures it)."""
    got = {}

    def read(k):
        def fn(h):
            got[k] = h
            if k == max(layers):
                raise Reached
        return fn

    hooks = [at_layer(model, k, read(k)) for k in sorted(set(layers))]
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(**inputs)
    except Reached:
        pass
    finally:
        for h in hooks:
            h.remove()
    where = image_positions(model, inputs)
    return {k: h[where.to(h.device)].view(len(where), -1, h.shape[-1]).float() for k, h in got.items()}


def feature_kw(model, inputs):
    """What get_image_features needs besides the pixel values, taken from the processor's output for a chat."""
    return {"qwen": {"image_grid_thw": inputs.get("image_grid_thw")}, "pixtral": {"image_sizes": inputs.get("image_sizes")}}.get(family(model), {})


def features(original, pixel_values, kw):
    """Calls a get_image_features function and returns its result as one tensor [..., width] plus what is needed to give
    it back in the model's own form (Qwen: one tensor per picture; transformers 5: inside an output object)."""
    out = original(pixel_values, **kw)
    if hasattr(out, "pooler_output"):
        parts = out.pooler_output
        if isinstance(parts, (tuple, list)):
            return torch.cat(list(parts), 0), ("object", out, [len(o) for o in parts])
        return parts, ("object", out, None)
    if isinstance(out, (tuple, list)):
        return torch.cat(list(out), 0), [len(o) for o in out]
    return out, None


def back(tensor, form):
    if isinstance(form, tuple) and form[0] == "object":
        _, out, sizes = form
        out.pooler_output = tensor if sizes is None else tuple(torch.split(tensor, sizes))
        return out
    return tensor if form is None else tuple(torch.split(tensor, form))


FIXED_DATE = "2026-11-30"


def prepare(processor):
    """Makes the prompt the same for every model and every day:
    - models that think before they answer (Qwen3.5 and later) are asked to answer directly, as the others do: the first
      reply token is then the answer, which the forced-choice and probability readings need;
    - Mistral's template writes today's date into its default system prompt: the date is fixed (FIXED_DATE), the vendor's
      system prompt is otherwise kept; its tokenizer is reloaded with the fix Mistral asks for (fix_mistral_regex)."""
    template = getattr(processor, "chat_template", None)
    if isinstance(template, str):
        new = template
        if "enable_thinking" in new and not new.startswith("{%- set enable_thinking = false %}"):
            new = "{%- set enable_thinking = false %}" + new
        new = new.replace('strftime_now("%Y-%m-%d")', '"' + FIXED_DATE + '"')
        if new != template:
            processor.chat_template = new
            if getattr(processor, "tokenizer", None) is not None and isinstance(getattr(processor.tokenizer, "chat_template", None), str):
                processor.tokenizer.chat_template = new
    if type(processor).__name__ == "PixtralProcessor":
        from transformers import AutoTokenizer
        try:
            fixed = AutoTokenizer.from_pretrained(processor.tokenizer.name_or_path, fix_mistral_regex=True)
            fixed.chat_template = processor.tokenizer.chat_template
            processor.tokenizer = fixed
        except TypeError:
            pass
    return processor
