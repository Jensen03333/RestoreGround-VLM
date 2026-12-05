import datetime as dt
import hashlib
import json
from pathlib import Path
import runpy
import pytest

BASE=Path(__file__).resolve().parents[1]


def test_budget_includes_rental_idle_time():
    remaining=runpy.run_path(str(BASE/"scripts/budget.py"))["remaining"]
    cfg=dict(cap_rmb=50,reserve_rmb=2,hourly_rmb=2,start_timestamp=1000)
    assert remaining(cfg,1000)==24*3600
    assert remaining(cfg,1000+3600)==23*3600
    assert remaining(cfg,1000+25*3600)<0


def test_offline_bundle_verifier_detects_tampering(tmp_path):
    verify=runpy.run_path(str(BASE/"scripts/verify_bundle.py"))["verify"]
    p=tmp_path/"sample.json"
    p.write_bytes(b"{}")
    entry={"path":"sample.json","bytes":2,"sha256":hashlib.sha256(b"{}").hexdigest()}
    (tmp_path/"bundle-manifest.json").write_text(json.dumps({"files":[entry]}))
    assert verify(tmp_path)==1
    p.write_bytes(b"[]")
    with pytest.raises(ValueError,match="Checksum"):verify(tmp_path)
    entry["path"]="../outside"
    (tmp_path/"bundle-manifest.json").write_text(json.dumps({"files":[entry]}))
    with pytest.raises(ValueError,match="invalid"):verify(tmp_path)


def test_publication_scan_detects_sensitive_shapes(tmp_path):
    functions=runpy.run_path(str(BASE/"scripts/package_cloud.py"))
    target=tmp_path/"fixture.txt"
    target.write_text("hf_"+"X"*30)
    with pytest.raises(ValueError,match="secret"): functions["scan"](target)
    target.write_text("example: public dataset ID")
    functions["scan"](target)
