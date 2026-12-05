"""Run the official processor on every SFT conversation, without loading any VLM weights."""
import argparse
from collections import Counter
from pathlib import Path

from restoreground.io import Guard, event, rank, readj, rows, sha, writej


def main(path):
    guard=Guard("all_sft_processor_validation")
    guard.check()
    import torch
    from restoreground.geometry import parse
    from restoreground.modeling import GroundingCollator,processor_at
    torch.set_num_threads(1)
    cfg=readj("configs/model.json")
    processor=processor_at(path,cfg)
    collator=GroundingCollator(processor,cfg["max_sequence_tokens"])
    directory=Path("data/manifests")
    receipt=Path("reports/local/collator_audit.json")
    fingerprint=rank(sha(directory/"sft_clean.jsonl"),sha(directory/"sft_mixed.jsonl"),sha(directory/"views.jsonl"),
                     cfg,sha(Path(__file__)),sha("src/restoreground/modeling.py"))
    if receipt.exists() and readj(receipt)["fingerprint"]==fingerprint:
        print("Reusing completed processor validation")
        return
    stats={}
    for arm in ("clean","mixed"):
        maximum,minimum,n=0,None,0
        for r in rows(directory/f"sft_{arm}.jsonl"):
            if n%30==0: guard.check()
            batch=collator([r])
            lab=batch["labels"][0]
            actual=parse(processor.tokenizer.decode(lab[lab!=-100],skip_special_tokens=True).strip())
            expected=parse(r["messages"][-1]["content"])
            if actual!=expected or not (lab[batch["input_ids"][0]==processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")]==-100).all():
                raise ValueError(f"Invalid target mask or decoded text in {arm} {r['sample_id']}")
            length=batch["input_ids"].shape[1]
            minimum=length if minimum is None else min(minimum,length)
            maximum=max(maximum,length)
            n+=1
            if n%300==0: print(f"validated {arm} {n}",flush=True)
        stats[arm]=dict(checked=n,min_tokens=minimum,max_tokens=maximum)
    writej(receipt,dict(status="COMPLETED",fingerprint=fingerprint,model_weights_loaded=False,
                        revision=cfg["revision"],summary=stats))
    event("runs/logs/progress.jsonl",stage="all_sft_processor_validation",status="COMPLETED",arms=stats)
    print(stats)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--processor",default="data/cache/qwen_processor")
    main(ap.parse_args().processor)
