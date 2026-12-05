from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image

from restoreground.images import KINDS, clean_view, degrade, process, quality, restore
from restoreground.io import readj,sha

CFG=readj(Path(__file__).resolve().parents[1]/"configs/images.json")


def fixture_image():
    return np.random.default_rng(7).integers(0,256,(37,53,3),dtype=np.uint8)


@pytest.mark.parametrize("kind",KINDS)
def test_reproducible_dimensions(kind):
    a=fixture_image()
    before=a.copy()
    x,params,low=degrade(a,kind,CFG[kind][1],72)
    y,again,_=degrade(a,kind,CFG[kind][1],72)
    assert x.shape==a.shape and x.dtype==np.uint8 and np.array_equal(x,y)
    assert params==again and np.array_equal(before,a) and not np.array_equal(a,x)
    if kind=="downsample":
        assert low.shape[:2]==(12,18)
        restored,_=restore(low,kind,params,CFG,(53,37))
        assert np.array_equal(restored,cv2.resize(low,(53,37),interpolation=cv2.INTER_CUBIC))
    if kind=="gaussian":
        other,_,_=degrade(a,kind,CFG[kind][1],73)
        assert not np.array_equal(other,x)


def test_psnr_ssim_math():
    a=np.zeros((30,30,3),np.uint8)
    b=np.full_like(a,10)
    identical=quality(a,a)
    assert identical=={"psnr_db":None,"perfect_match":True,"ssim":1.0}
    result=quality(a,b)
    assert result["psnr_db"]==pytest.approx(20*np.log10(255/10))
    assert result["ssim"]==pytest.approx(6.5025/106.5025,abs=1e-5)
    with pytest.raises(ValueError):quality(a,a[:7])


def test_views_are_paired_and_resumable(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    pic=tmp_path/"original.jpg"
    Image.fromarray(fixture_image()).save(pic)
    source=dict(original=str(pic),image_id=7,split="test",image_sha256=sha(pic),width=53,height=37)
    views,changed=process(source,CFG,"test-config")
    assert changed and len(views)==7
    assert all(r["image_id"]==7 and r["split"]=="test" and Path(r["path"]).is_file() for r in views)
    assert sha(pic)==source["image_sha256"]
    cached,changed=process(source,CFG,"test-config")
    assert cached==views and not changed
    Path(views[-1]["path"]).write_bytes(b"corrupt fixture")
    assert process(source,CFG,"test-config")[1]
    assert clean_view(fixture_image(),25).shape[1]==25


def test_optional_weights_report_missing(tmp_path,monkeypatch):
    from restoreground.pretrained import weights_for
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError,match="--download"): weights_for("nafnet",False)
