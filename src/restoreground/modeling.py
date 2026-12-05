"""Shared processor, model loader, assistant-only collator and text-tower LoRA."""
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from .io import readj


def processor_at(path, cfg):
    return AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=False,
                                          use_fast=False, min_pixels=cfg["min_pixels"], max_pixels=cfg["max_pixels"])


def model_at(path):
    if not torch.cuda.is_available():
        raise RuntimeError("Production Qwen requires an authorized CUDA instance. Use the tiny CPU interface check locally.")
    if not Path(path, "model.safetensors.index.json").is_file():
        raise FileNotFoundError("Missing Qwen weights. Run scripts/cloud.sh download on the authorized GPU instance.")
    provenance = Path(path, "RG_SOURCE.json")
    cfg = readj("configs/model.json")
    if not provenance.is_file() or readj(provenance) != {
        "repository":cfg["id"], "revision":cfg["revision"], "weights":readj("configs/qwen-shards.json")
    }:
        raise ValueError("Model directory is missing the verified pinned download receipt")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True, dtype=dtype,
        attn_implementation="sdpa", device_map={"":0}, low_cpu_mem_usage=True)


def attach_lora(model, cfg):
    opts = cfg["lora"]
    targets = [name for name, layer in model.named_modules()
               if ".language_model.layers." in name and ".self_attn." in name
               and name.rsplit(".",1)[-1] in opts["projections"] and isinstance(layer, torch.nn.Linear)]
    expected = len(opts["projections"]) * model.config.text_config.num_hidden_layers
    if len(targets) != expected:
        raise ValueError(f"Expected {expected} text projections, found {len(targets)}")
    adapter = get_peft_model(model, LoraConfig(
        r=opts["r"], lora_alpha=opts["alpha"], lora_dropout=opts["dropout"], bias="none",
        target_modules=targets, task_type="CAUSAL_LM"))
    if any(p.requires_grad and ("lora_" not in n or ".visual." in n) for n,p in adapter.named_parameters()):
        raise RuntimeError("Unexpected trainable base or vision parameters")
    return adapter


class GroundingCollator:
    """Right-pad for teacher forcing. Verify the exact expanded multimodal prefix per example."""
    def __init__(self, processor, limit):
        self.processor, self.limit = processor, limit
        self.processor.tokenizer.padding_side = "right"

    def __call__(self, examples):
        prompts, full, images = [], [], []
        for r in examples:
            dialog = r["messages"]
            with Image.open(dialog[1]["content"][0]["image"]) as src:
                images.append(src.convert("RGB"))
            prompts.append(self.processor.apply_chat_template(dialog[:-1], tokenize=False, add_generation_prompt=True))
            full.append(self.processor.apply_chat_template(dialog, tokenize=False, add_generation_prompt=False))
        try:
            batch = self.processor(text=full, images=images, padding=True, return_tensors="pt")
            prefix = self.processor(text=prompts, images=images, padding=True, return_tensors="pt")
        finally:
            for img in images:
                img.close()
        if batch.input_ids.shape[1] > self.limit:
            raise ValueError("Conversation exceeds the sequence cap; keep all vision tokens and the complete target.")
        labels = batch.input_ids.clone()
        labels[batch.attention_mask == 0] = -100
        for i, mask in enumerate(prefix.attention_mask):
            length = int(mask.sum())
            if not torch.equal(prefix.input_ids[i, :length], batch.input_ids[i, :length]):
                raise ValueError("Template prefix diverged; cannot safely mask labels")
            labels[i, :length] = -100
            if not (labels[i] != -100).any():
                raise ValueError("No assistant target tokens")
        batch["labels"] = labels
        return dict(batch)


def generate_one(model, processor, conversation, max_new_tokens):
    path = conversation[1]["content"][0]["image"]
    prompt = processor.apply_chat_template(conversation[:2], tokenize=False, add_generation_prompt=True)
    with Image.open(path) as image:
        batch = processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt")
    batch = batch.to(model.device)
    with torch.inference_mode():
        generated = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
    response = generated[:, batch.input_ids.shape[1]:]
    return processor.batch_decode(response, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
