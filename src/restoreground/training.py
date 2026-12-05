"""One training implementation for both arms, with separate dry, overfit and full run directories."""
import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from .io import JsonlDataset, canon, event, gpu_info, rank, readj, rows, sha, writej
from .modeling import GroundingCollator, attach_lora, model_at, processor_at
from .recipes import ROOT, view_index
from .selection import validation_recipe, validation_scores


def latest_complete(folder):
    candidates = sorted(folder.glob("checkpoint-[0-9]*"), key=lambda p:int(p.name.split("-")[-1]), reverse=True)
    for c in candidates:
        if all((c/f).is_file() for f in ("trainer_state.json","optimizer.pt","scheduler.pt","rng_state.pth","adapter_model.safetensors","adapter_config.json")):
            return str(c)
    return None


class Recorder(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        event(self.path, step=state.global_step, values={k:float(v) if isinstance(v,(float,int)) else str(v) for k,v in (logs or {}).items()})


def training_args(run, cfg, mode):
    tc = cfg["train"]
    bf16 = torch.cuda.is_bf16_supported()
    return TrainingArguments(
        output_dir=str(run), per_device_train_batch_size=tc["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=tc["gradient_accumulation"] if mode=="full" else 1,
        num_train_epochs=tc["epochs"], max_steps={"full":-1,"dry":1,"overfit":32}[mode],
        learning_rate=tc["learning_rate"], lr_scheduler_type="constant" if mode=="overfit" else "linear",
        warmup_ratio=0.03 if mode=="full" else 0, bf16=bf16, fp16=not bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
        save_strategy="steps", save_steps=tc["save_steps"] if mode=="full" else 1 if mode=="dry" else 8,
        eval_strategy="steps" if mode=="full" else "no", eval_steps=tc["save_steps"] if mode=="full" else None,
        prediction_loss_only=True, load_best_model_at_end=False,
        save_total_limit=None if mode=="full" else 2, save_safetensors=True, save_only_model=False, logging_steps=1,
        report_to=[], remove_unused_columns=False, dataloader_num_workers=0, dataloader_pin_memory=False,
        seed=cfg["seed"], data_seed=cfg["seed"], optim="adamw_torch", disable_tqdm=True)


def train(arm, mode, model_dir):
    cfg = readj("configs/model.json")
    set_seed(cfg["seed"])
    path = Path(f"data/manifests/sft_{arm}.jsonl")
    dataset = JsonlDataset(path)
    if mode != "full":
        dataset = dataset[:4 if mode=="overfit" else 1]
    if not dataset:
        raise ValueError("Empty training recipe")
    run = Path("runs/training") / arm / mode
    run.mkdir(parents=True, exist_ok=True)
    inputs = [cfg, sha(path), arm, mode]
    model_code = sha(Path(__file__).with_name("modeling.py"))
    signature = rank(*inputs, sha(Path(__file__)), model_code)
    if mode == "full":
        signature = rank(signature, sha(ROOT/"val.jsonl"), sha(ROOT/"views.jsonl"),
                         sha(Path(__file__).with_name("selection.py")), sha(Path(__file__).with_name("recipes.py")))
    meta = run / "run.json"
    compatible = {signature}
    if mode != "full":
        # These completed smoke runs predate the full-training validation protocol.
        compatible.add(rank(*inputs, "9f3896dceb6f70163d8bfd73c72f8494bb9d0fc5e713a3870d746c9d821bb012", model_code))
    if meta.exists() and readj(meta)["signature"] not in compatible:
        raise ValueError("Existing run has different inputs. Choose a fresh project run directory.")
    if (run/"finished.json").exists() and (run/"adapter/adapter_model.safetensors").is_file():
        if sha(run/"adapter/adapter_model.safetensors") != readj(run/"finished.json")["adapter_sha256"]:
            raise ValueError("Saved adapter differs from its training receipt")
        print(f"Reusing finished {arm}/{mode}")
        return
    checkpoint = latest_complete(run)
    if not meta.exists():
        writej(meta,dict(signature=signature,model=cfg,arm=arm,mode=mode,examples=len(dataset),gpu=gpu_info(),
                         source_sha256=sha(path),python=sys.version))
    model = attach_lora(model_at(model_dir),cfg)
    model.config.use_cache = False
    processor = processor_at(model_dir,cfg)
    evaluation = dataset[:4]
    args = training_args(run,cfg,mode)
    if mode == "full":
        evaluation = validation_recipe(rows(ROOT/"val.jsonl"),view_index(),cfg["seed"])
        selected = [{"sample_id":r["sample_id"],"variant":r["variant"]} for r in evaluation]
        writej(run/"validation-selection.json",dict(split="val",recipe=selected,signature=rank(selected)))
        writej(run/"training-arguments.json",{k:v for k,v in args.to_dict().items()
                                             if k not in {"hub_token","push_to_hub_token"}})
    trainer = Trainer(model=model,args=args,train_dataset=dataset,eval_dataset=evaluation,
                      data_collator=GroundingCollator(processor,cfg["max_sequence_tokens"]),
                      callbacks=[Recorder(run/"loss.jsonl")])
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    baseline = None
    if mode == "overfit":
        before_file = run/"before.json"
        if not before_file.exists():
            writej(before_file,{"eval_loss":trainer.evaluate()["eval_loss"]})
        baseline = readj(before_file)["eval_loss"]
    event(run/"events.jsonl", stage="start",resume=Path(checkpoint).name if checkpoint else None)
    result = trainer.train(resume_from_checkpoint=checkpoint)
    after = trainer.evaluate()["eval_loss"] if mode=="overfit" else None
    final_step = trainer.state.global_step
    if mode == "full" and not any(r.get("step")==final_step and "eval_loss" in r for r in trainer.state.log_history):
        trainer.evaluate()
    adapter = run/"adapter"
    adapter.mkdir(exist_ok=True)
    model.save_pretrained(str(adapter),safe_serialization=True)
    processor.save_pretrained(str(adapter))
    trainer.save_state()
    if mode == "full":
        best_step, scores = validation_scores(trainer.state.log_history,final_step)
        best_dir = "adapter" if best_step==final_step else f"checkpoint-{best_step}"
        best_digest = sha(run/best_dir/"adapter_model.safetensors")
        writej(run/"best-checkpoint.json",dict(metric="eval_loss",direction="min",split="val",
               recipe_signature=rank(selected),candidates=scores,best_step=best_step,final_step=final_step,
               adapter_directory=best_dir,adapter_sha256=best_digest))
    summary = dict(arm=arm,mode=mode,examples=len(dataset),global_step=trainer.state.global_step,
                   current_session_seconds=time.perf_counter()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(),metrics=result.metrics,
                   before_eval_loss=baseline,after_eval_loss=after,
                   loss_decreased=(after < baseline) if baseline is not None else None,
                   adapter_sha256=sha(adapter/"adapter_model.safetensors"))
    writej(run/"finished.json",summary)
    event(run/"events.jsonl",stage="finished",global_step=trainer.state.global_step)
    print(canon(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=["clean","mixed"],required=True)
    p.add_argument("--mode",choices=["dry","overfit","full"],required=True)
    p.add_argument("--model-dir",default="weights/qwen")
    a=p.parse_args()
    train(a.arm,a.mode,a.model_dir)
