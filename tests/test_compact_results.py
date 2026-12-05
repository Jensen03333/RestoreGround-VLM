import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from restoreground.selection import validation_recipe, validation_scores

SCRIPTS=Path(__file__).resolve().parents[1]/"scripts"
sys.path.insert(0,str(SCRIPTS))
import result_bundle as rb
import download_results as dr


def test_compact_package_excludes_base_and_intermediate_weights(tmp_path):
    for name in ("weights/qwen/model.safetensors", "models/clean/checkpoint-25/adapter_model.safetensors",
                 "training/optimizer.pt", "gallery/photos/3/unrelated.jpg", "../predictions/x.jsonl"):
        with pytest.raises(ValueError):
            rb.controlled_name(name)
    with pytest.raises(ValueError,match="12"):
        rb.check_limit({f"gallery/photos/{i}/original.jpg":{"bytes":1} for i in range(13)},rb.LIMIT)
    with pytest.raises(ValueError,match="limit"):
        rb.check_limit({"predictions/base.jsonl":{"bytes":rb.LIMIT+1}},rb.LIMIT)


def test_compact_package_roundtrip_detects_local_damage(tmp_path):
    src=tmp_path/"source.txt"
    src.write_bytes(b"real file bytes for integrity test\n")
    archive=tmp_path/"part.zip"
    receipt=rb.make_zip({"training/logs/one.log":src},archive,"validation")
    assert receipt["sha256"]==rb.checksum(archive)
    dest=tmp_path/"Results"
    inventory=rb.unpack(archive,dest)["files"]
    assert (dest/"training/logs/one.log").read_bytes()==src.read_bytes()
    assert rb.make_zip({"training/logs/one.log":src},archive,"validation")==receipt
    (dest/"training/logs/one.log").write_bytes(b"changed")
    with pytest.raises(ValueError,match="checksum"):
        rb.verify_files(dest,inventory)
    with pytest.raises(ValueError,match="checksum"):
        rb.unpack(archive,dest)


def test_best_is_selected_using_shared_validation_and_final_has_a_score():
    samples=[dict(sample_id=f"s{i}",image_id=i,split="val",expression="a target",bbox_1000=[1,2,3,4]) for i in range(10)]
    kinds=("clean","gaussian","motion","downsample","jpeg")
    views={(i,v):dict(split="val",path=f"{i}.png") for i in range(10) for v in kinds}
    a=validation_recipe(samples,views,42)
    b=validation_recipe(reversed(samples),views,42)
    assert a==b and sorted(r["variant"] for r in a)==sorted(kinds*2)
    samples[0]["split"]="test"
    with pytest.raises(ValueError,match="held-out"):
        validation_recipe(samples,views,42)
    best,scores=validation_scores([{"step":2,"eval_loss":1.0},{"step":4,"eval_loss":1.2}],4)
    assert best==2 and len(scores)==2
    with pytest.raises(ValueError,match="final"):
        validation_scores(scores,5)
    with pytest.raises(ValueError,match="invalid"):
        validation_scores([{"step":1,"eval_loss":float("nan")}],1)


def test_equal_best_and_final_adapter_is_transferred_once(tmp_path):
    folder=tmp_path/"runs/training/clean/full"
    adapter=folder/"adapter"
    adapter.mkdir(parents=True)
    header={f"test.lora_{side}.weight":dict(dtype="F32",shape=[1,1],data_offsets=offsets)
            for side,offsets in (("A",[0,4]),("B",[4,8]))}
    encoded=json.dumps(header).encode()
    weights=len(encoded).to_bytes(8,"little")+encoded+bytes(8)
    (adapter/"adapter_model.safetensors").write_bytes(weights)
    (adapter/"adapter_config.json").write_text(json.dumps(dict(peft_type="LORA",r=1)))
    digest=hashlib.sha256(weights).hexdigest()
    (folder/"finished.json").write_text(json.dumps(dict(global_step=25,adapter_sha256=digest)))
    (folder/"best-checkpoint.json").write_text(json.dumps(dict(split="val",final_step=25,best_step=25,
        adapter_directory="adapter",adapter_sha256=digest,candidates=[{"step":25,"eval_loss":1.0}])))
    for n in ("run.json","loss.jsonl","events.jsonl","trainer_state.json","training-arguments.json","validation-selection.json"):
        (folder/n).write_text("{}")
    sources=rb.stage_sources(tmp_path,"clean-train")
    assert [n for n in sources if n.endswith(".safetensors")]==["models/clean/final/adapter_model.safetensors"]
    versions=json.loads(sources["models/clean/versions.json"])["versions"]
    assert versions["final"]==versions["best"]
    assert rb.verify_lora_weights(adapter/"adapter_model.safetensors")==dict(tensors=2,parameters=2,bytes=len(weights))
    header["base.embed_tokens.weight"]=dict(dtype="F32",shape=[1,1],data_offsets=[8,12])
    encoded=json.dumps(header).encode()
    (adapter/"adapter_model.safetensors").write_bytes(len(encoded).to_bytes(8,"little")+encoded+bytes(12))
    with pytest.raises(ValueError,match="Non-LoRA"):
        rb.verify_lora_weights(adapter/"adapter_model.safetensors")


def test_stage_readiness_requires_the_finished_jsonl_export(tmp_path):
    cfg=tmp_path/"configs"
    cfg.mkdir()
    (cfg/"experiments.json").write_text(json.dumps({"E1":["base",["clean"]] }))
    manifest=tmp_path/"data/manifests"
    manifest.mkdir(parents=True)
    (manifest/"test.jsonl").write_text('{"sample_id":"test"}\n')
    dest=tmp_path/"runs/inference/base/test"
    dest.mkdir(parents=True)
    with sqlite3.connect(dest/"predictions.sqlite") as db:
        db.execute("CREATE TABLE predictions(id INTEGER)")
        db.execute("INSERT INTO predictions VALUES (1)")
    assert "base-test" not in rb.study_status(tmp_path)["ready"]
    (dest/"predictions.jsonl").write_text("{}\n")
    assert rb.study_status(tmp_path)["ready"]==["base-test"]


def test_free_space_is_checked_before_transferring_any_artifact(tmp_path,monkeypatch):
    from types import SimpleNamespace
    options=SimpleNamespace(results=tmp_path/"Results",remote_project="/data/project",ssh_config=None,
                            cache=tmp_path/"cache",limit_bytes=rb.LIMIT,host="unit",remote_python="python3")
    monkeypatch.setattr(dr,"call_exporter",lambda *args: dict(stage="validation",archive="validation.zip",
                        files=1,archive_bytes=100,content_bytes=110,sha256="1"*64))
    monkeypatch.setattr(rb.shutil,"disk_usage",lambda path: SimpleNamespace(free=1024))
    monkeypatch.setattr(dr,"fetch_verified_archive",lambda *args: pytest.fail("Started a transfer to a full disk"))
    with pytest.raises(OSError,match="free disk"):
        dr.get_stage("validation",options)
