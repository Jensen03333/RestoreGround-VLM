"""Build equal-budget training conversations and frozen inference inputs."""
from collections import Counter
from pathlib import Path

from .geometry import parse
from .images import KINDS
from .io import Guard, canon, event, rank, readj, rows, sha, write_rows, writej

SYSTEM = (
    'Ground the referring expression in the image. Return exactly one JSON object with keys '
    '"target", "bbox_1000", "status". Copy the expression into "target". For "located", '
    'give integer [x1,y1,x2,y2] edges normalized to 0..1000, with origin at the top left. '
    'For "not_found" or "uncertain", give null for bbox_1000. Do not add prose.'
)
ROOT = Path("data/manifests")


def messages(expression, path, gt=None):
    conversation = [{"role":"system","content":SYSTEM},
                    {"role":"user","content":[{"type":"image","image":path},
                                               {"type":"text","text":expression}]}]
    if gt is not None:
        answer = {"target":expression, "bbox_1000":gt, "status":"located"}
        conversation.append({"role":"assistant", "content":canon(answer)})
    return conversation


def view_index():
    return {(r["image_id"], r["variant"]):r for r in rows(ROOT / "views.jsonl")}


def paired(samples, index, seed):
    ordered = sorted(samples, key=lambda r:rank(seed, "mixed", r["sample_id"]))
    domains = ("clean", *KINDS)
    for i, row in enumerate(ordered):
        pair = []
        for variant in ("clean", domains[i % len(domains)]):
            view = index[row["image_id"], variant]
            if row["split"] != view["split"] or not Path(view["path"]).is_file():
                raise ValueError(f"Invalid training view for {row['sample_id']}")
            convo = messages(row["expression"], view["path"], row["bbox_1000"])
            if parse(convo[-1]["content"])["bbox_1000"] != row["bbox_1000"]:
                raise ValueError("Assistant target fails schema round-trip")
            pair.append(dict(sample_id=row["sample_id"], image_id=row["image_id"], split="train",
                             variant=variant, strength=view["strength"], messages=convo))
        yield pair


def main():
    Guard("training_recipes").check()
    samples = list(rows(ROOT / "samples.jsonl"))
    index = view_index()
    for a in samples:
        for v in ("clean", *KINDS, "nlm", "bicubic"):
            view = index[a["image_id"], v]
            if a["split"] != view["split"] or not Path(view["path"]).is_file():
                raise ValueError(f"Missing or cross-split {v} view for {a['sample_id']}")
    clean, mixed = [], []
    counts, strength = Counter(), Counter()
    for a, b in paired((r for r in samples if r["split"] == "train"), index, readj("configs/model.json")["seed"]):
        clean.append(a)
        mixed.append(b)
        counts[b["variant"]] += 1
        strength[b["variant"] + "/" + b["strength"]] += 1
    write_rows(ROOT / "sft_clean.jsonl", clean)
    write_rows(ROOT / "sft_mixed.jsonl", mixed)
    for split in ("val", "test"):
        write_rows(ROOT / f"{split}.jsonl", (r for r in samples if r["split"] == split))
    summary = dict(examples_per_arm=len(clean), matching_sample_ids=[r["sample_id"] for r in clean] == [r["sample_id"] for r in mixed],
                   mixed_counts=dict(counts), mixed_strength=dict(strength),
                   manifest_sha256={p.name:sha(p) for p in (ROOT/"sft_clean.jsonl",ROOT/"sft_mixed.jsonl",ROOT/"test.jsonl",ROOT/"val.jsonl")})
    writej("reports/local/recipes.json", summary)
    event("runs/logs/progress.jsonl", stage="training_recipes", status="COMPLETED", examples=len(clean))
    print(canon(summary))


if __name__ == "__main__":
    main()
