import json
import pytest
from PIL import Image
from restoreground.data import audit, unpack, validate_image
from restoreground.io import JsonlDataset


def row(sample="g1",image=1,split="train",digest="a",expr="person in blue"):
    return dict(sample_id=sample,image_id=image,split=split,image_sha256=digest,expression=expr)


def test_repeated_images_in_one_split():
    assert audit([row(),row("g2",expr="other object"),row("g3",2,"test","b")])==2


@pytest.mark.parametrize("other",[row("g2",split="test"),row("g2",2,"test","a"),row(image=2),row("g2",expr="PERSON IN BLUE")])
def test_leak_or_duplicate_rejected(other):
    with pytest.raises(ValueError): audit([row(),other])


def test_image_validation(tmp_path):
    p=tmp_path/"photo.jpg"
    with pytest.raises(FileNotFoundError): validate_image(p,50,21)
    Image.new("RGB",(50,21)).save(p)
    validate_image(p,50,21)
    with pytest.raises(ValueError): validate_image(p,21,50)
    p.write_bytes(b"truncated")
    with pytest.raises(OSError): validate_image(p,50,21)


def test_training_manifest_random_access_handles_utf8_and_blank_lines(tmp_path):
    p=tmp_path/"samples.jsonl"
    p.write_bytes(('{"word":"猫"}\r\n\n{"word":"cup"}\n').encode())
    ds=JsonlDataset(p)
    assert len(ds)==2 and ds[1]=={"word":"cup"} and ds[:1]==[{"word":"猫"}]
    with pytest.raises(IndexError): _=ds[3]


def test_xywh_mapping_and_source_split():
    meta=dict(id=1,width=100,height=80,license=4,file_name="COCO_train2014_000000000001.jpg",flickr_url="https://example.org/10_x.jpg")
    src=dict(image_id=1,ann_id=8,ref_id=3,split="val",raw_image_info=json.dumps(meta),
             raw_anns=json.dumps(dict(id=8,image_id=1,bbox=[10,20,25,30])))
    result=unpack(src,"val",[4])
    assert result["bbox_xyxy"]==[10,20,35,50] and result["bbox_1000"]==[100,250,350,625]
    with pytest.raises(ValueError): unpack(src,"test",[4])
    with pytest.raises(ValueError): unpack(src,"val",[5])
