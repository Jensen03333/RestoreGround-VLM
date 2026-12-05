"""Offline CPU integration check. Random, reduced architecture. No pretrained VLM weights."""
import math
import tempfile
from pathlib import Path

from restoreground.io import Guard, readj, rows, writej


def main():
    Guard("tiny_cpu_interface").check()
    import torch
    from peft import PeftModel
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Trainer, TrainingArguments, set_seed
    from restoreground.geometry import parse
    from restoreground.modeling import GroundingCollator, attach_lora, generate_one, processor_at
    from restoreground.recipes import messages

    set_seed(42)
    torch.set_num_threads(1)
    cfg = readj("configs/model.json")
    cfg.update(min_pixels=4*28*28, max_pixels=16*28*28)
    processor = processor_at("data/cache/qwen_processor",cfg)
    vocab = len(processor.tokenizer)
    visual = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=64,
                  patch_size=14, spatial_merge_size=2, temporal_patch_size=2, fullatt_block_indexes=[0], window_size=112)
    text = dict(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, rope_scaling={"rope_type":"default","mrope_section":[2,3,3]},
                tie_word_embeddings=True, bos_token_id=151643, eos_token_id=151645, pad_token_id=151643)
    config = Qwen2_5_VLConfig(vision_config=visual, text_config=text, tie_word_embeddings=True,
              image_token_id=151655, video_token_id=151656, vision_start_token_id=151652, vision_end_token_id=151653)
    base = Qwen2_5_VLForConditionalGeneration(config)
    model = attach_lora(base,cfg)
    sample = next(rows("data/manifests/selection.jsonl"))
    image = next(r["path"] for r in rows("data/manifests/smoke_views.jsonl") if r["variant"]=="clean")
    ex = {"messages":messages(sample["expression"],image,sample["bbox_1000"])}
    extra = {"messages":messages("different length test",image,sample["bbox_1000"])}
    collator = GroundingCollator(processor,1024)
    batch = collator([ex,extra])
    targets = batch["labels"][0]
    decoded = processor.tokenizer.decode(targets[targets!=-100],skip_special_tokens=True).strip()
    assert parse(decoded)["bbox_1000"] == sample["bbox_1000"]
    assert torch.all(batch["labels"][batch["input_ids"]==151655] == -100)
    assert torch.all(batch["labels"][batch["attention_mask"]==0] == -100)
    del batch
    with tempfile.TemporaryDirectory(dir="runs") as tmp:
        cfg_train = TrainingArguments(output_dir=tmp,use_cpu=True,per_device_train_batch_size=1,max_steps=1,
            learning_rate=1e-3,save_steps=1,logging_steps=1,report_to=[],disable_tqdm=True,remove_unused_columns=False,
            dataloader_num_workers=0,dataloader_pin_memory=False,gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant":False})
        trainer = Trainer(model=model,args=cfg_train,train_dataset=[ex],data_collator=collator)
        result = trainer.train()
        assert math.isfinite(result.training_loss) and result.global_step==1
        from restoreground.training import latest_complete
        ckpt = latest_complete(Path(tmp))
        assert ckpt is not None
        fresh = Qwen2_5_VLForConditionalGeneration(config)
        evaluation = PeftModel.from_pretrained(fresh,ckpt).eval()
        _ = generate_one(evaluation,processor,ex["messages"][:2],2)
        # Resume the optimizer and scheduler, not just adapter weights.
        cfg_train.max_steps = 2
        resumed = Trainer(model=model,args=cfg_train,train_dataset=[ex],data_collator=collator).train(resume_from_checkpoint=ckpt)
        assert resumed.global_step==2
    result = {"status":"COMPLETED","scope":"random tiny CPU interface only","base_weights_loaded":False,
              "processor_revision":cfg["revision"],"padded_examples_checked":2,
              "train_step":1,"resumed_step":2,"max_new_tokens_in_generate":2,
              "vision_parameters_trainable":sum(p.numel() for n,p in model.named_parameters() if ".visual." in n and p.requires_grad),
              "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad)}
    writej("reports/local/tiny_interface.json",result)
    print(result)


if __name__=="__main__":
    main()
