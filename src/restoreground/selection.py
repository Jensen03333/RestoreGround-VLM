"""Choose an adapter on a fixed, held-out validation recipe shared by both training arms."""
import math

from .io import rank
from .recipes import messages


def validation_recipe(samples, views, seed):
    domains = ("clean", "gaussian", "motion", "downsample", "jpeg")
    ordered = sorted(samples, key=lambda r: rank(seed, "checkpoint-validation", r["sample_id"]))
    result = []
    seen = set()
    for i, sample in enumerate(ordered):
        variant = domains[i % len(domains)]
        view = views[sample["image_id"], variant]
        if sample["split"] != "val" or view["split"] != "val" or sample["sample_id"] in seen:
            raise ValueError("Checkpoint selection requires unique held-out validation expressions")
        seen.add(sample["sample_id"])
        result.append(dict(sample_id=sample["sample_id"], variant=variant,
                           messages=messages(sample["expression"], view["path"], sample["bbox_1000"])))
    if not result:
        raise ValueError("Empty validation recipe")
    return result


def validation_scores(history, final_step):
    scores = {}
    for row in history:
        if "eval_loss" in row:
            step, loss = int(row["step"]), float(row["eval_loss"])
            if step <= 0 or not math.isfinite(loss):
                raise ValueError("A checkpoint validation score is invalid")
            scores[step] = loss
    if final_step not in scores:
        raise ValueError("The final adapter must be evaluated on the same validation set")
    best = min(scores, key=lambda step: (scores[step], step))
    return best, [{"step": step, "eval_loss": scores[step]} for step in sorted(scores)]
