import json
from collections import Counter
import pytest

from restoreground.evaluation import area_bins, experiment_result, score
from restoreground.inference import Predictions,experiment_tasks
from restoreground.io import readj,rows
from restoreground.recipes import paired


def sample(i,split="train"):
    return dict(image_id=i,sample_id=str(i),split=split,expression=f"target {i}",
                bbox_1000=[100,200,500,700],bbox_xyxy=[10,20,50,70],width=100,height=100)


def test_equal_budget_train_arms(tmp_path):
    fake=tmp_path/"unit.png"
    fake.touch()
    data=[sample(i) for i in range(25)]
    lookup={(i,v):dict(split="train",path=str(fake),strength="unit") for i in range(25)
            for v in ("clean","gaussian","motion","downsample","jpeg")}
    pairs=list(paired(data,lookup,42))
    assert [a["sample_id"] for a,b in pairs]==[b["sample_id"] for a,b in pairs]
    assert Counter(b["variant"] for a,b in pairs)=={v:5 for i,v in lookup if i==0}
    assert all(a["messages"][-1]==b["messages"][-1] for a,b in pairs)
    lookup[0,"clean"]["split"]="test"
    with pytest.raises(ValueError):list(paired(data,lookup,42))


def test_denominator_cannot_drop_failures():
    gt=sample(1)
    good=score(json.dumps({"status":"located","bbox_1000":gt["bbox_1000"],"target":"x"}),gt)
    invalid=score("perhaps [100,200,500,700]",gt)
    abstain=score('{"status":"not_found","bbox_1000":null,"target":"x"}',gt)
    items=[dict(r,latency_s=1) for r in (good,invalid,abstain)]
    metrics=experiment_result(items,3)
    assert metrics["miou"]==pytest.approx(1/3) and metrics["iou_at_50"]==pytest.approx(1/3)
    assert metrics["format_validity"]==pytest.approx(2/3) and metrics["center_n"]==1
    assert metrics["mean_center_error"]==0
    assert experiment_result([],3)["status"]=="NOT_RUN" and experiment_result([],3)["miou"] is None
    assert experiment_result(items[:1],3)["status"]=="BLOCKED"


def test_transactional_predictions(tmp_path):
    db=Predictions(tmp_path,"fingerprint")
    p=dict(experiment="E1",sample_id="g1",variant="clean",raw="unit fixture")
    db.put(p)
    db.db.close()
    db=Predictions(tmp_path,"fingerprint")
    assert db.has("E1","g1","clean")
    db.export(tmp_path/"records.jsonl")
    assert list(rows(tmp_path/"records.jsonl"))==[p]
    db.db.close()
    with pytest.raises(ValueError): Predictions(tmp_path,"different")


def test_fixed_grid_same_test_examples():
    data=[sample(i,"test") for i in range(2)]
    matrix=readj("configs/experiments.json")
    lookup={(r["image_id"],v):{"split":"test","variant":v,"output_size":[100,100]} for r in data
            for arm,vs in matrix.values() for v in vs}
    all_keys=set()
    for arm in ("base","clean","mixed"):
        for exp,r,v in experiment_tasks(arm,"test",data,lookup,matrix):
            all_keys.add((exp,r["image_id"],v["variant"]))
    assert len(all_keys)==38
    assert area_bins(data[0],lookup[0,"clean"])==(">=10%","32-96px")


def test_masked_predictions_never_fill_missing_grid():
    result=experiment_result([],600)
    assert result["predictions"]==0 and result["expected"]==600 and result["miou"] is None
