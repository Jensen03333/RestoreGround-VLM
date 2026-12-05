"""Greedy, single-image grounding with transactional per-prediction checkpoints."""
import argparse
import sqlite3
import time
from pathlib import Path

from .io import canon, event, rank, readj, rows, sha, write_rows
from .recipes import ROOT, messages, view_index


def experiment_tasks(arm, split, samples, index, matrix):
    for exp, (owner, variants) in matrix.items():
        if owner != arm:
            continue
        for r in samples:
            if r["split"] != split:
                raise ValueError("Wrong split in fixed manifest")
            for v in variants:
                view = index[r["image_id"],v]
                if view["split"] != split:
                    raise ValueError("View split leakage")
                yield exp,r,view


class Predictions:
    def __init__(self,folder,signature):
        folder.mkdir(parents=True,exist_ok=True)
        self.db = sqlite3.connect(folder/"predictions.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (k TEXT PRIMARY KEY,v TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS predictions (experiment TEXT,sample TEXT,view TEXT,payload TEXT,PRIMARY KEY(experiment,sample,view))")
        saved = self.db.execute("SELECT v FROM metadata WHERE k='signature'").fetchone()
        if saved and saved[0] != signature:
            self.db.close()
            raise ValueError("Existing predictions use different inputs or adapter. Use a separate run directory.")
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES('signature',?)",(signature,))
        self.db.commit()

    def has(self,exp,sid,view):
        return self.db.execute("SELECT 1 FROM predictions WHERE experiment=? AND sample=? AND view=?",(exp,sid,view)).fetchone() is not None

    def put(self,p):
        with self.db:
            self.db.execute("INSERT INTO predictions VALUES(?,?,?,?)",(p["experiment"],p["sample_id"],p["variant"],canon(p)))

    def export(self,path):
        import json
        write_rows(path,(json.loads(r[0]) for r in self.db.execute("SELECT payload FROM predictions ORDER BY experiment,sample,view")))


def run_signature(arm,split,adapter_digest):
    code = [sha(Path(__file__).with_name(n)) for n in ("modeling.py","recipes.py","inference.py")]
    return rank(code,readj("configs/model.json"),readj("configs/experiments.json"),
                sha(ROOT/f"{split}.jsonl"),sha(ROOT/"views.jsonl"),arm,adapter_digest)


def infer(arm,split,limit,model_dir,experiments=None):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from .modeling import generate_one, model_at, processor_at
    cfg, matrix = readj("configs/model.json"),readj("configs/experiments.json")
    set_seed(cfg["seed"])
    table = Path("runs/inference")/arm/split
    fixed = ROOT/f"{split}.jsonl"
    samples, views = list(rows(fixed)),view_index()
    adapter = Path("runs/training")/arm/"full"/"adapter"
    digest = "base"
    if arm!="base":
        if not (adapter.parent/"finished.json").is_file():
            raise FileNotFoundError(f"Full {arm} adapter has no completed training receipt")
        digest = sha(adapter/"adapter_model.safetensors")
        if digest != readj(adapter.parent/"finished.json")["adapter_sha256"]:
            raise ValueError("Adapter checksum differs from its completion receipt")
    signature = run_signature(arm,split,digest)
    cache = Predictions(table,signature)
    tasks = [(exp,r,v) for exp,r,v in experiment_tasks(arm,split,samples,views,matrix)
             if (not experiments or exp in experiments) and not cache.has(exp,r["sample_id"],v["variant"])]
    if limit:
        tasks = tasks[:limit]
    try:
        if tasks:
            model = model_at(model_dir)
            if arm!="base":
                model = PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
            model.eval()
            processor = processor_at(model_dir,cfg)
            torch.cuda.reset_peak_memory_stats()
            for i,(exp,r,v) in enumerate(tasks,1):
                torch.cuda.synchronize()
                start = time.perf_counter()
                raw = generate_one(model,processor,messages(r["expression"],v["path"]),cfg["max_new_tokens"])
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                cache.put(dict(experiment=exp,sample_id=r["sample_id"],image_id=r["image_id"],
                          variant=v["variant"],strength=v["strength"],split=split,model_arm=arm,raw=raw,
                          latency_s=elapsed,signature=signature,adapter_sha256=digest))
                if i==1 or i%25==0:
                    event(table/"progress.jsonl",processed_this_session=i, experiment=exp,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),last_latency_s=elapsed)
    finally:
        cache.export(table/"predictions.jsonl")
        cache.db.close()
    print(f"{arm}/{split}: {len(tasks)} new generations; committed rows exported")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=["base","clean","mixed"],required=True)
    p.add_argument("--split",choices=["val","test"],default="test")
    p.add_argument("--limit",type=int,default=0,help="Maximum new predictions in this invocation, zero for all")
    p.add_argument("--experiment",action="append",choices=[f"E{i}" for i in range(1,10)])
    p.add_argument("--model-dir",default="weights/qwen")
    a=p.parse_args()
    if a.limit<0: p.error("--limit must be nonnegative")
    infer(a.arm,a.split,a.limit,a.model_dir,a.experiment)
