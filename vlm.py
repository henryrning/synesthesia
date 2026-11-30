"""The places where the vision-language models differ: where the vision encoder sits, how its layers are named, and how a
batch of pictures becomes image tokens (what the language model reads).

  Gemma 3       model.model.vision_tower (SigLIP); every picture is resized to 896 x 896 -> 256 tokens (16 x 16)
  Qwen2.5-VL    model.model.visual (its own ViT); the number of tokens follows the picture size, so here every picture is
                first resized to 512 x 512 (the size of all benchmark pictures) -> 504 x 504 inside -> 324 tokens (18 x 18)
"""
import torch

SIDE = 512


def base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def family(model):
    return "qwen" if hasattr(base(model).model, "visual") else "gemma"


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
        return r".*visual\.blocks\.\d+\.(attn\.qkv|attn\.proj" + (r"|mlp\.gate_proj|mlp\.up_proj|mlp\.down_proj" if mlp else "") + ")"
    return r".*vision_tower.*\.(q_proj|k_proj|v_proj|out_proj" + ("|fc1|fc2" if mlp else "") + ")"


def grid(model):
    """Image tokens per side for a 512 x 512 picture."""
    return 18 if family(model) == "qwen" else 16


def pixels(model, processor, images):
    """The encoder's input for a list of pictures (for Qwen: the patches and the grid of every picture)."""
    device = vision_device(model)
    if family(model) == "qwen":
        out = processor.image_processor(images=[im.convert("RGB").resize((SIDE, SIDE)) for im in images], return_tensors="pt")
        return out["pixel_values"].to(device, dtype=torch.bfloat16), out["image_grid_thw"].to(device)
    return processor.image_processor(images=images, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)


def tokens(model, px):
    """Image tokens [pictures, tokens per picture, width], float32, with gradient when the encoder has trainable weights."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if family(model) == "qwen":
            return torch.stack(list(model.get_image_features(px[0], px[1]))).float()
        return model.get_image_features(px).float()


def features(original, pixel_values, kw):
    """Calls a get_image_features function and returns its result as one tensor [..., width] plus what is needed to give
    it back in the model's own form (Qwen returns one tensor per picture)."""
    out = original(pixel_values, **kw)
    if isinstance(out, (tuple, list)):
        return torch.cat(list(out), 0), [len(o) for o in out]
    return out, None


def back(tensor, sizes):
    return tensor if sizes is None else tuple(torch.split(tensor, sizes))
