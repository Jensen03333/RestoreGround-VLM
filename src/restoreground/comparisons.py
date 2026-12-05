"""Estimate strict-IoU changes on matched inputs, keeping each photograph's expressions together."""
from collections import defaultdict
from statistics import fmean

import numpy as np

from .evaluation import csv_file
from .geometry import iou
from .io import writej
from .showcase_data import DEGRADATIONS


def expression_alignment(samples, records):
    """Compare each clean-image reply with its target and the other labeled targets on that photo."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    has_pixels = False
    for row in records:
        if row["v"] == "clean":
            sample = samples[row["id"]]
            groups[row["arm"]][sample["image_id"]][tuple(sample["bbox_1000"])].append(row)
            has_pixels = has_pixels or "pixel_box" in row
    policies = [("strict", "box")]
    if has_pixels:
        policies.append(("processor_pixels_posthoc", "pixel_box"))
    summaries = []
    for arm, photos in sorted(groups.items()):
        for policy, key in policies:
            matched, alternatives = [], []
            targets = expressions = located = 0
            for photo in photos.values():
                if len(photo) < 2:
                    continue
                own_means, other_means = [], []
                for target, observations in photo.items():
                    boxes = [r[key] for r in observations]
                    other_targets = [box for box in photo if box != target]
                    own_means.append(fmean(iou(box, target) for box in boxes))
                    other_means.append(fmean(iou(box, other) for box in boxes for other in other_targets))
                    expressions += len(boxes)
                    located += sum(box is not None for box in boxes)
                targets += len(photo)
                # Equal target weight cancels a fixed per-photo reply even with unequal synonym counts.
                matched.append(fmean(own_means))
                alternatives.append(fmean(other_means))
            summaries.append(dict(arm=arm, policy=policy, photos=len(matched), targets=targets,
                expressions=expressions, located=located, matched_iou=fmean(matched) if matched else None,
                other_iou=fmean(alternatives) if alternatives else None,
                mean_gap=fmean(a-b for a,b in zip(matched, alternatives)) if matched else None))
    return summaries


def paired_summary(pairs, seed, repeats=2000):
    photos = defaultdict(list)
    values = []
    for image_id, old_score, new_score in pairs:
        delta = new_score - old_score
        photos[image_id].append(delta)
        values.append(delta)
    if not values:
        raise ValueError("No matched observations for this contrast")
    sums = np.array([sum(photos[k]) for k in sorted(photos)])
    counts = np.array([len(photos[k]) for k in sorted(photos)])
    indices = np.random.default_rng(seed).integers(0, len(photos), size=(repeats, len(photos)))
    estimates = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    low, high = np.quantile(estimates, [.025, .975])
    return dict(n=len(values), images=len(photos), mean_delta_iou=float(np.mean(values)),
                ci_low=float(low), ci_high=float(high), higher=sum(v>0 for v in values),
                equal=sum(v==0 for v in values), lower=sum(v<0 for v in values))


def comparisons(results, samples, records, seed=42):
    by_input = {(r["id"],r["arm"],r["v"]):r["iou"] for r in records}
    matches = [("mixed_vs_clean_clean", "clean", "mixed", [("clean","clean")]),
               ("mixed_vs_clean_degraded", "clean", "mixed", [(v,v) for v in DEGRADATIONS])]
    for arm in ("base", "mixed"):
        for source, restored in (("gaussian","nlm"),("downsample","bicubic")):
            matches.append((arm+"_"+restored, arm, arm, [(source,restored)]))
    output = []
    for name, old_arm, new_arm, variants in matches:
        values = ((s["image_id"], by_input[sid, old_arm, a], by_input[sid, new_arm, b])
                  for sid,s in sorted(samples.items()) for a,b in variants)
        output.append(dict(contrast=name, **paired_summary(values,seed)))
    csv_file(results/"metrics/paired_contrasts.csv", output)
    writej(results/"metrics/paired_contrasts.json", dict(unit="paired expression and input", cluster="image_id",
           method="percentile cluster bootstrap; whole images sampled with replacement",
           replicates=2000, seed=seed, contrasts=output))
    return output
