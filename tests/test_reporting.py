from pathlib import Path
import shutil
from PIL import Image
import pytest

from restoreground.evaluation import evaluate
from restoreground.inference import Predictions,run_signature
from restoreground.io import readj,write_rows

ROOT=Path(__file__).resolve().parents[1]


def test_completed_partial_and_missing_experiments(tmp_path,monkeypatch):
    # Fabricated parser-test responses live only in pytest's temporary directory.
    monkeypatch.chdir(tmp_path)
    shutil.copytree(ROOT/"configs","configs")
    pic=Path("unit.png")
    Image.new("RGB",(48,48)).save(pic)
    sample=dict(sample_id="unit",image_id=1,split="test",width=48,height=48,expression="test object",
                bbox_xyxy=[1,1,20,20],bbox_1000=[21,21,417,417])
    write_rows("data/manifests/test.jsonl",[sample])
    variants=("clean","gaussian","motion","jpeg","downsample","nlm","bicubic")
    write_rows("data/manifests/views.jsonl",(dict(image_id=1,split="test",variant=v,strength="unit",path=str(pic),
               output_size=[48,48],ssim=.2,psnr_db=12) for v in variants))
    signature=run_signature("base","test","base")
    p=dict(sample_id="unit",image_id=1,strength="unit",raw="invalid test response",latency_s=.1,
           split="test",model_arm="base",adapter_sha256="base",signature=signature)
    cache=Predictions(Path("runs/inference/base/test"),signature)
    cache.put(dict(p,experiment="E1",variant="clean"))
    cache.put(dict(p,experiment="E2",variant="gaussian"))
    cache.db.close()
    result=evaluate()
    assert result["E1"]["status"]=="COMPLETED" and result["E1"]["miou"]==0
    assert result["E2"]["status"]=="BLOCKED" and result["E2"]["miou"] is None
    assert result["E9"]["status"]=="NOT_RUN"
    assert Path("reports/cloud/grounding_overlay.png").exists()
    assert not Path("reports/cloud/clean_vs_mixed.png").exists()
    assert len(readj("reports/cloud/bad_cases.json"))==1
    sample["expression"]="changed after inference"
    write_rows("data/manifests/test.jsonl",[sample])
    with pytest.raises(ValueError,match="provenance"):evaluate()
