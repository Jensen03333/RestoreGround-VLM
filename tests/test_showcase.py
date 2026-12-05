import hashlib
import json
from pathlib import Path
import sys

import pytest

from restoreground.comparisons import expression_alignment, paired_summary
from restoreground.coordinate_diagnostic import pixel_score
from restoreground.showcase_data import remove_single_json_fence, score_record
from restoreground.showcase_report import stored_adapter_elements

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from download_results import fetch_verified_archive
from build_results import write_display_data


def test_fence_diagnostic_preserves_primary_and_rejects_extra_prose():
    fence = chr(96)*3
    payload = '{"target":"unit","bbox_1000":[100,100,500,500],"status":"located"}'
    raw = fence+"JSON\n"+payload+"\n"+fence
    gt = dict(bbox_1000=[100,100,500,500],bbox_xyxy=[10,10,50,50],width=100,height=100)
    p = dict(raw=raw,sample_id="unit",model_arm="base",experiment="E1",variant="clean",strength="clean",latency_s=1)
    r = score_record(p,gt,dict(output_size=[100,100]))
    assert r["status"]=="invalid" and r["box"] is None and r["iou"]==0
    assert r["alt_status"]=="located" and r["alt_iou"]==1 and r["raw"]==raw
    for text in (payload,raw+"\nExplanation",fence+"python\n"+payload+"\n"+fence,
                 fence+"json\n"+raw+"\n"+fence,"prefix "+raw):
        assert remove_single_json_fence(text)==(text,False)


def test_paired_cluster_keeps_all_expressions_and_original_weighting():
    pairs = [(1,0,1),(1,.5,.5),(1,1,0),(2,0,1)]
    a = paired_summary(pairs,42)
    b = paired_summary(reversed(pairs),42)
    assert a==b and a["n"]==4 and a["images"]==2
    assert (a["higher"],a["equal"],a["lower"])==(2,1,1)
    assert a["mean_delta_iou"]==.25 and (a["ci_low"],a["ci_high"])==(0,1)
    with pytest.raises(ValueError):
        paired_summary([],42)


def test_posthoc_pixel_rule_scales_each_axis_and_never_clips_or_picks_the_best():
    gt=[100,200,600,800]
    r={"alt_box":[20,20,120,80],"alt_status":"located"}
    status,converted,score=pixel_score(r,gt,[200,100])
    assert status=="located" and converted==gt and score==1
    # Coordinates that match GT under the primary convention can be invalid under the pixel convention.
    assert pixel_score({"alt_box":gt,"alt_status":"located"},gt,[200,100])==("out_of_grid",None,0)
    assert pixel_score({"alt_box":None,"alt_status":"invalid"},gt,[200,100])==("invalid",None,0)
    assert r["alt_box"]==[20,20,120,80]


def test_same_photo_fixed_box_cancels_repeated_expressions_and_excludes_single_targets():
    left, right = [0,0,200,200], [500,500,800,800]
    samples = {s:dict(image_id=image,bbox_1000=gt) for s,image,gt in (
        ("a",1,left),("b",1,left),("c",1,right),("d",2,left))}
    records = [dict(id=s,arm="clean",v="clean",box=left,pixel_box=sample["bbox_1000"])
               for s,sample in samples.items()]
    fixed, aligned = expression_alignment(samples,records)
    assert (fixed["photos"],fixed["targets"],fixed["expressions"]) == (1,2,3)
    assert fixed["matched_iou"] == fixed["other_iou"] == .5 and fixed["mean_gap"] == 0
    assert aligned["matched_iou"] == 1 and aligned["other_iou"] == 0 and aligned["mean_gap"] == 1
    records[2]["pixel_box"] = None
    assert expression_alignment(samples,records)[1]["matched_iou"] == .5
    single = expression_alignment(samples,[records[-1]])[0]
    assert single["photos"] == 0 and single["mean_gap"] is None


def test_offline_data_retains_literal_reply_and_cannot_end_script(tmp_path):
    raw = 'literal </script> & "target"\u2028'
    write_display_data(tmp_path, {"raw":raw})
    text = (tmp_path/"static/results-data.js").read_text(encoding="utf-8")
    assert "</script>" not in text and "&" not in text and chr(0x2028) not in text
    assert json.loads(text.removeprefix("window.RESTOREGROUND = ").strip().removesuffix(";"))=={"raw":raw}


def test_safetensors_parameter_count_reads_header_only(tmp_path):
    header = json.dumps({"__metadata__":{"format":"pt"},"a":{"shape":[2,3]},"b":{"shape":[1,4]}}).encode()
    file = tmp_path/"adapter_model.safetensors"
    file.write_bytes(len(header).to_bytes(8,"little")+header)
    assert stored_adapter_elements(file)==10


def test_transfer_repairs_corrupt_partial_without_touching_cloud_source(tmp_path,monkeypatch):
    payload = b"verified transfer fixture"
    receipt = {"archive_bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest()}
    path = tmp_path/"stage-digest.zip.part"
    path.write_bytes(b"x"*len(payload))
    commands=[]
    def sftp(argv,input,check):
        commands.append(input)
        path.write_bytes(payload)
    monkeypatch.setattr("download_results.subprocess.run",sftp)
    fetch_verified_archive(path,"/owned/validation.zip",receipt,[],"alias")
    assert path.read_bytes()==payload and len(commands)==1 and commands[0].startswith(b"get ")
    fetch_verified_archive(path,"/owned/validation.zip",receipt,[],"alias")
    assert len(commands)==1
