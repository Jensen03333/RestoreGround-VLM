import json
import math
import pytest

from restoreground.geometry import center_error, denormalize, iou, normalize, parse


def answer(box=None,status="located"):
    return {"target":"object","bbox_1000":box,"status":status}


def test_full_normalization_and_round_trip():
    assert normalize([0,0,640,480],640,480)==[0,0,1000,1000]
    box=[12.1,38,248.5,199.8]
    back=denormalize(normalize(box,353,271),353,271)
    assert max(abs(a-b) for a,b in zip(box,back))<=.177


@pytest.mark.parametrize("box",[[0,0,0,2],[4,0,3,5],[-1,0,2,3],[0,0,1001,80],[0,0,True,80],[0.0,0,30,30],[],None])
def test_invalid_located_boxes(box):
    with pytest.raises(ValueError): parse(json.dumps(answer(box)))


@pytest.mark.parametrize("text",['Text 1,2,3,4 before JSON','{"target":"x","target":"y","bbox_1000":null,"status":"uncertain"}',
                                   '[]','{}','{"target":"x","bbox_1000":NaN,"status":"located"}',
                                   '{"target":"x","bbox_1000":null,"status":"unknown"}',
                                   '{"target":"","bbox_1000":null,"status":"uncertain"}'])
def test_strict_document(text):
    with pytest.raises(ValueError): parse(text)


@pytest.mark.parametrize("status",["not_found","uncertain"])
def test_abstentions(status):
    assert parse(json.dumps(answer(status=status)))["bbox_1000"] is None
    with pytest.raises(ValueError): parse(json.dumps(answer([1,2,3,4],status)))


def test_order_and_evidence():
    assert parse('{"evidence":"1, 2, 3, 4","status":"located","bbox_1000":[10,20,90,95],"target":"x"}')["bbox_1000"]==[10,20,90,95]


def test_invalid_reference_boxes():
    with pytest.raises(ValueError): normalize([1,1,1.001,1.001],320,240)
    with pytest.raises(ValueError): denormalize([0,0,1,2],0,240)


def test_iou_and_center():
    a,b=[0,0,400,400],[200,200,600,600]
    assert iou(a,a)==1 and iou(a,None)==0 and iou(a,[400,0,500,400])==0
    assert iou(a,b)==pytest.approx(1/7)
    assert center_error(a,b,640,480)==pytest.approx(.2)
    assert center_error(a,[200,0,600,400],640,480)==pytest.approx(128/800)
