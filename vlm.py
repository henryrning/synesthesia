"""The places where the vision-language models differ: where the vision encoder sits, how its layers are named, and how a
batch of pictures becomes image tokens (what the language model reads).

  Gemma 3       model.model.vision_tower (SigLIP); every picture is resized to 896 x 896 -> 256 tokens (16 x 16)
  Qwen2.5-VL    model.model.visual (its own ViT); the number of tokens follows the picture size, so here every picture is
                first resized to 512 x 512 (the size of all benchmark pictures) -> 504 x 504 inside -> 324 tokens (18 x 18)
  Qwen3.5 / 3.6 / 3.8   model.model.visual as well (patch 16, merged 2 x 2): 512 x 512 -> 256 tokens (16 x 16). Needs
                transformers 5 (PYTHONPATH pylibs_tf5), where get_image_features returns an object whose pooler_output holds
                the tokens of each picture. These models think before they answer unless told not to: prepare() turns that off.
  Mistral 3 (Ministral 3, Mistral Small 3.x)   model.model.vision_tower is a Pixtral encoder (patch 14, merged 2 x 2 by the
                projector): a 512 x 512 picture is resized to 532 x 532 -> 361 tokens (19 x 19). transformers 5 as for Qwen3.5.
  Llama 3.2 Vision   model.model.vision_model + multi_modal_projector; the language model reads the picture through
                cross-attention layers, not through tokens in the text. A 512 x 512 picture becomes one 560 x 560 tile
                (plus three empty tiles, which the encoder still processes and the picture's tokens attend to):
                1 class token + 40 x 40 patch tokens = 1601 tokens of width 4096. "Image tokens" here = those 1601.
  Gemma 4 (31B) model.model.vision_tower (27 layers; every linear layer is wrapped: <name>.linear); the image processor cuts the picture
                into 16 x 16 patches and gives their positions (image_position_ids), which get_image_features needs; at 560 soft
                tokens a 512 x 512 picture becomes 23 x 23 = 529 tokens (the same pixels as through the chat template: checked 12-07).
                Gemma 4 12B is another architecture (Gemma4UnifiedModel): no vision encoder, one linear layer per patch -> not supported here.
  InternVL 3.5  model.model.vision_tower (24 layers); a 512 x 512 picture is one 448 x 448 tile -> 256 tokens (16 x 16; the image
                processor alone gives the same pixels as the chat template for a square picture: checked 12-07; photographs are
                one tile here and several in a chat). get_image_features needs the layer and the selection of the config.
  Phi-4-reasoning-vision-15B   (the repository's own code, loaded by phi4.py; transformers 4.56) model.model.vision_tower is a wrapper
                around a SigLIP2 encoder (wrapper.vision_tower.vision_model.encoder.layers, 27 layers; the output of the last but one
                is used, so the last layer's adapter gets no gradient) + model.model.mm_projector. Patches of 16 px: a 512 x 512
                picture gives 32 x 32 = 1024 tokens of width 5120. The image processor is given max_num_patches = 1024, so no
                padded patch exists (the repository's 3600 pads and then drops the padding: the same scores, checked 12-07).
                Image tokens = encode_images(...), the tensors the repository's forward puts at the picture's place in the text.
"""
import os

import torch

SIDE = 512


def base(model):
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def family(model):
    if type(base(model)).__name__.startswith("Phi4"):
        return "phi4"
    core = base(model).model
    if hasattr(core, "visual"):
        return "qwen"
    if hasattr(core, "vision_model"):
        return "mllama"
    if type(base(model)).__name__.startswith("InternVL"):
        return "internvl"
    if hasattr(core.vision_tower.config, "pooling_kernel_size"):
        return "gemma4"
    return "pixtral" if type(core.vision_tower).__name__.startswith("Pixtral") or "Pixtral" in type(getattr(core.vision_tower, "base_model", core.vision_tower)).__name__ else "gemma"


def vision(model):
    core = base(model).model
    return {"qwen": lambda: core.visual, "mllama": lambda: core.vision_model}.get(family(model), lambda: core.vision_tower)()


def set_vision(model, module):
    core = base(model).model
    if family(model) == "qwen":
        core.visual = module
    elif family(model) == "mllama":
        core.vision_model = module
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
    if family(model) == "mllama":
        return r".*vision_model\.(transformer|global_transformer)\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)" + (r"|mlp\.fc1|mlp\.fc2" if mlp else "") + ")"
    if family(model) == "pixtral":
        return r".*vision_tower\.transformer\.layers\.\d+\.(attention\.(q_proj|k_proj|v_proj|o_proj)" + (r"|feed_forward\.(gate_proj|up_proj|down_proj)" if mlp else "") + ")"
    if family(model) == "gemma4":          # the wrapped layers' inner nn.Linear (peft cannot adapt the wrapper: probe job 25052999)
        return r".*vision_tower\.encoder\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)" + (r"|mlp\.(gate_proj|up_proj|down_proj)" if mlp else "") + r")\.linear"
    if family(model) == "phi4":          # the encoder's blocks only (the general pattern below would also take the pooling head, which the model does not use)
        return r".*vision_tower\.vision_tower\.vision_model\.encoder\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)" + (r"|mlp\.(fc1|fc2)" if mlp else "") + ")"
    if family(model) == "internvl":          # (the general pattern below misses its attention output layer, named projection_layer)
        return r".*vision_tower\.encoder\.layer\.\d+\.(attention\.(q_proj|k_proj|v_proj|projection_layer)" + (r"|mlp\.(fc1|fc2)" if mlp else "") + ")"
    return r".*vision_tower.*\.(q_proj|k_proj|v_proj|out_proj" + ("|fc1|fc2" if mlp else "") + ")"


def grid(model):
    """Image tokens per side for a 512 x 512 picture (Llama 3.2 Vision: the patch tokens, after the class token)."""
    if family(model) == "mllama":
        c = vision(model).config
        return c.image_size // c.patch_size                            # 560 // 14 = 40
    if family(model) == "pixtral":
        return -(-SIDE // (vision(model).config.patch_size * base(model).config.spatial_merge_size))      # the picture is enlarged to the next multiple of 28: 19
    if family(model) == "qwen":
        c = vision(model).config
        return SIDE // (c.patch_size * c.spatial_merge_size)          # Qwen2.5-VL: 512 // 28 = 18; Qwen3.5 and later: 512 // 32 = 16
    if family(model) == "gemma4":          # Gemma 4: a square picture gets floor(sqrt(tokens)) per side: 16 / 23 / 33 for 280 / 560 / 1120
        return int(gemma4_tokens() ** 0.5)
    if family(model) == "phi4":
        return SIDE // vision(model).vision_tower.config.patch_size          # 512 // 16 = 32
    return 16


# Gemma 4: image tokens per picture. The vendor allows 70 / 140 / 280 / 560 / 1120 and ships 280. Each token is the AVERAGE of
# 3 x 3 patches, so at 280 (16 x 16 tokens for the 512 page) a digit's colour is mixed with its neighbours' and counting
# drops when the colours are drawn. Tried 280 / 560 / 1120 on the dev suite (Gemma 4 31B, id9_basic, change against black):
#   280: figure +19.5, count -3.8, gap +5.2 (n.s.);  560: +20.8, +22.2, +8.8;  1120: +23.2, +42.5, +9.5 (black baseline of count drops)
# Rule: the smallest setting at which all three tasks gain with the 95% interval above 0  ->  560.  SYN_SOFT_TOKENS overrides.
GEMMA4_TOKENS = 560


def gemma4_tokens():
    return int(os.environ.get("SYN_SOFT_TOKENS", GEMMA4_TOKENS))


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
    if family(model) == "mllama":
        out = processor.image_processor(images=[[im.convert("RGB")] for im in images], return_tensors="pt")
        assert bool((out["aspect_ratio_ids"] == 1).all()), "one tile per picture expected"
        return out["pixel_values"].to(device, dtype=torch.bfloat16), out["aspect_ratio_ids"].to(device), out["aspect_ratio_mask"].to(device)
    if family(model) == "gemma4":          # (prepare() has set the number of soft tokens; pictures of another shape are made square, as for Qwen)
        out = processor.image_processor(images=[im.convert("RGB").resize((SIDE, SIDE)) for im in images], return_tensors="pt")
        return out["pixel_values"].to(device, dtype=torch.bfloat16), out["image_position_ids"].to(device)
    if family(model) == "phi4":          # as phi4.Processor does for a chat; at most grid x grid patches, so nothing is padded (pictures of another shape are made square, as for Qwen)
        out = processor.inner.image_processor([im.convert("RGB").resize((SIDE, SIDE)) for im in images], return_tensors="pt", max_num_patches=grid(model) ** 2)
        assert bool(out["pixel_attention_mask"].all()) and out["pixel_values"].shape[1] == grid(model) ** 2, "a padded patch"
        return {"pixel_values": out["pixel_values"].to(device, dtype=torch.bfloat16), "pixel_attention_mask": out["pixel_attention_mask"].to(device),
                "spatial_shapes": out["spatial_shapes"]}
    return processor.image_processor(images=images, return_tensors="pt")["pixel_values"].to(device, dtype=torch.bfloat16)


def tokens(model, px):
    """Image tokens [pictures, tokens per picture, width], float32, with gradient when the encoder has trainable weights."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if family(model) == "qwen":
            out = model.get_image_features(px[0], px[1])
            return torch.stack(list(getattr(out, "pooler_output", out))).float()
        if family(model) == "mllama":
            return states(model, *px)[:, 0, 0].float()
        if family(model) == "pixtral":
            return torch.stack(list(model.get_image_features(px[0], image_sizes=px[1]).pooler_output)).float()
        if family(model) == "gemma4":
            return torch.stack(list(model.get_image_features(px[0], px[1]).pooler_output)).float()
        if family(model) == "phi4":          # one tensor per picture [tokens, width], after the projector: what the forward splices into the text
            return torch.stack(list(base(model).encode_images(px))).float()
        if family(model) == "internvl":
            c = base(model).config
            return model.get_image_features(px, vision_feature_layer=c.vision_feature_layer, vision_feature_select_strategy=c.vision_feature_select_strategy).pooler_output.float()
        return model.get_image_features(px).float()


def keep_ids(model):
    """Phi-4: the repository's forward overwrites the picture's place in the CALLER's input_ids (-200 -> 0), so the same inputs given a
    second time would be read without the picture (the ink term gives them to the unchanged and then to the adapted model). The
    forward gets a copy instead. Other models: nothing is done."""
    if family(model) != "phi4":
        return model
    core = base(model)
    before = core.prepare_inputs_labels_for_multimodal

    def copied(input_ids, *a, **kw):
        return before(input_ids.clone() if torch.is_tensor(input_ids) else input_ids, *a, **kw)
    core.prepare_inputs_labels_for_multimodal = copied
    return model


def states(model, pixel_values, aspect_ratio_ids, aspect_ratio_mask):
    """Llama 3.2 Vision: what the cross-attention layers read, [pictures, 1, tiles, 1601, width]."""
    core = base(model).model
    out = core.vision_model(pixel_values=pixel_values, aspect_ratio_ids=aspect_ratio_ids, aspect_ratio_mask=aspect_ratio_mask)[0]
    return core.multi_modal_projector(out)


def feature_kw(model, inputs):
    """What get_image_features needs besides the pixel values, taken from the processor's output for a chat."""
    return {"qwen": {"image_grid_thw": inputs.get("image_grid_thw")}, "pixtral": {"image_sizes": inputs.get("image_sizes")}}.get(family(model), {"image_position_ids": inputs.get("image_position_ids")} if family(model) == "gemma4" else {})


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
        if "enable_thinking" in new and not new.startswith("{%- set enable_thinking = false %}") and os.environ.get("SYN_THINK") != "1":          # SYN_THINK=1: the model's own thinking stays on
            new = "{%- set enable_thinking = false %}" + new
        new = new.replace('strftime_now("%Y-%m-%d")', '"' + FIXED_DATE + '"')
        if new != template:
            processor.chat_template = new
            if getattr(processor, "tokenizer", None) is not None and isinstance(getattr(processor.tokenizer, "chat_template", None), str):
                processor.tokenizer.chat_template = new
    if hasattr(getattr(processor, "image_processor", None), "max_soft_tokens"):          # Gemma 4 only
        soft = gemma4_tokens()
        processor.image_processor.max_soft_tokens = soft
        processor.image_seq_length = soft
    if type(processor).__name__ == "PixtralProcessor":
        from transformers import AutoTokenizer
        try:
            fixed = AutoTokenizer.from_pretrained(processor.tokenizer.name_or_path, fix_mistral_regex=True)
            fixed.chat_template = processor.tokenizer.chat_template
            processor.tokenizer = fixed
        except TypeError:
            pass
    return processor
