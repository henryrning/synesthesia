"""Phi-4-reasoning-vision-15B (microsoft/Phi-4-reasoning-vision-15B) behind the interface the other models have.

The model is not in the transformers library: it is loaded with trust_remote_code, i.e. with the two Python files of
its own repository (modeling_phi4_visionr.py, processing_phi4_visionr.py; read on 2026-12-07: no network, shell or file
access besides reading the weights). What differs from the other models and is handled here:

- loading: the vision encoder's weights (fine-tuned SigLIP2 so400m patch16 NaFlex) are inside the checkpoint and the
  repository code reads them only when it is given a LOCAL FOLDER (with the hub name it would take Google's original
  SigLIP2 instead). load_model() therefore hands over the snapshot folder of the cache;
- prompt: the picture is the text "<image>" in the user turn ("<image>\\n" + question, as in the repository's
  sample_inference.py); the processor has no chat template of its own, the tokenizer's is used;
- reasoning off: the model starts its reply with "<nothink>" or "<think>". "<nothink>" is appended after the
  assistant header, so the next token is the first token of the answer (decision of 2026-12-07: reasoning off);
- padding: on the left, in the prompt and in the model (config.tokenizer_padding_side), so the last position is the
  reply's first token for every row of a batch;
- decoding: the repository's generation defaults sample (temperature 0.8); they are set to greedy.

A 512 x 512 picture gives 32 x 32 = 1024 image tokens (patch 16, no upscaling)."""
import torch

NAME = "Phi-4-reasoning-vision"
NOTHINK = "<nothink>"
IMAGE = "<image>"
IMAGE_INDEX = -200          # the repository's IMAGE_TOKEN_INDEX: the place of a picture in input_ids


def is_phi4(model_id):
    return NAME in str(model_id)


def folder(model_id):
    import os
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import try_to_load_from_cache          # (snapshot_download refuses the folder: README and data card were not fetched)
    found = try_to_load_from_cache(model_id, "config.json")
    assert isinstance(found, str), f"{model_id} is not in the Hugging Face cache"
    return os.path.dirname(found)


def load_model(model_id, **kw):
    from transformers import AutoModelForCausalLM
    kw = {"dtype": torch.bfloat16, "device_map": "auto", **kw}
    model = AutoModelForCausalLM.from_pretrained(folder(model_id), trust_remote_code=True, **kw)
    model.config.tokenizer_padding_side = "left"
    g = model.generation_config
    g.do_sample, g.temperature, g.top_p = False, None, None
    # (12-07 22:11) generate() counts the prompt with ONE place per picture (cache_position), while the sequence the language model reads holds the
    # picture's tokens (1024 for a 512 x 512 picture). The repository's forward hands that count on; with transformers 4.56 a batch that has padding then
    # gets an attention mask of the prompt's size, not the sequence's (error "expanded size ... 1465 ... 442"; found by logs/phi4_train_check.py, job
    # 25087728). Without the count the language model counts the sequence itself (as it already does in a plain forward call, whose results do not change).
    import functools
    forward = model.forward

    @functools.wraps(forward)          # (generate() reads the forward's argument names)
    def counted(*a, **kw):
        kw.pop("cache_position", None)
        return forward(*a, **kw)
    model.forward = counted
    return model


class Processor:
    """apply_chat_template / batch_decode / tokenizer as the scripts use them on the other models' processors."""

    chat_template = None

    def __init__(self, model_id):
        from transformers import AutoProcessor
        self.inner = AutoProcessor.from_pretrained(folder(model_id), trust_remote_code=True)
        self.tokenizer = self.inner.tokenizer
        self.tokenizer.padding_side = "left"
        self.max_num_patches = None          # None: the repository's own value (3600, padded); a number: passed to the image processor

    def text(self, chat, add_generation_prompt):
        """One chat (the scripts' form: content = list of {"type": "image" | "text"}) as the prompt text and its pictures."""
        messages, images = [], []
        for m in chat:
            content = m["content"]
            if not isinstance(content, str):
                found = [c["image"] for c in content if c["type"] == "image"]
                images += found
                content = (IMAGE + "\n") * len(found) + "".join(c["text"] for c in content if c["type"] == "text")
            if m["role"] == "assistant" and not content.startswith(NOTHINK):
                content = NOTHINK + content
            messages.append({"role": m["role"], "content": content})
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        return text + (NOTHINK if add_generation_prompt else ""), images

    def apply_chat_template(self, chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                            return_tensors="pt", **kw):
        from transformers import BatchFeature
        single = bool(chats) and isinstance(chats[0], dict)
        chats = [chats] if single else chats
        texts, images = [], []
        for chat in chats:
            t, ims = self.text(chat, add_generation_prompt)
            texts.append(t)
            images += ims
        if not tokenize:
            return texts[0] if single else texts
        ids = []
        for t in texts:
            parts = [self.tokenizer(p, add_special_tokens=False).input_ids for p in t.split(IMAGE)]
            row = list(parts[0])
            for p in parts[1:]:
                row += [IMAGE_INDEX] + p
            ids.append(row)
        longest = max(len(r) for r in ids)
        pad = self.tokenizer.pad_token_id
        data = {"input_ids": torch.tensor([[pad] * (longest - len(r)) + r for r in ids]),
                "attention_mask": torch.tensor([[0] * (longest - len(r)) + [1] * len(r) for r in ids])}
        if images:
            more = {} if self.max_num_patches is None else {"max_num_patches": self.max_num_patches}
            data.update(self.inner.image_processor([im.convert("RGB") for im in images], return_tensors="pt", **more))
        return BatchFeature(data=data)

    def batch_decode(self, *a, **kw):
        return self.tokenizer.batch_decode(*a, **kw)

    def decode(self, *a, **kw):
        return self.tokenizer.decode(*a, **kw)
