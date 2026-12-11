from io import BytesIO
import json
from zipfile import ZipFile

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.cash.augmentation import augment
from app.cash.importers import import_zip
from app.cash.live import associate_hand
from app.cash.models import Acquisition, Annotation, Box, CashObject, Edit
from app.cash.recognition import CashRecognitionService, Tesseract, ocr_candidate, shape_proposals
from app.cash.store import CATALOG, Conflict, DatasetStore, encode, validate_boxes
from app.main import create_app


def texture(seed=3):
    rng = np.random.default_rng(seed)
    frame = np.full((180,310,3),40,np.uint8)
    for _ in range(120):
        x,y = rng.integers([16,16],[294,164])
        cv2.circle(frame,(int(x),int(y)),int(rng.integers(2,8)),(230,230,230),-1)
    return frame


def permission(source="local",split="train",session=None):
    return Acquisition(authorized=True,source=source,license="Fixture geométrico propio",split=split,session=session)


def archive(data):
    content = BytesIO()
    with ZipFile(content,"w") as zip_file:
        for name, raw in data.items():
            zip_file.writestr(name,raw)
    return content.getvalue()


def test_catalog_duplicate_review_partition_and_export(tmp_path):
    assert len(CATALOG)==15
    assert all(isinstance(row["cents"],int) for row in CATALOG)
    assert {row["cents"] for row in CATALOG if row["kind"]=="coin"} == {5,10,20,50,100,200,500,1000,2000}
    store=DatasetStore(tmp_path/"cash")
    sample=store.add(texture(),"abstract.png",permission(session="s1"))
    with pytest.raises(Conflict,match="registrada"):
        store.add(texture(),"renamed.png",permission("otro","val"))
    with pytest.raises(Conflict,match="partición"):
        store.add(texture(7),"new.png",permission("otro","val","s1"))
    box=Box(x1=0,y1=0,x2=310,y2=180)
    annotation=Annotation(class_id="banknote_200",box=box,side="front")
    assert store.statistics()["approved_images_by_class"]["banknote_200"]==0
    updated=store.edit(sample.id,Edit(revision=0,annotations=[annotation],approved=True))
    assert updated.revision==1
    with pytest.raises(Conflict,match="cambió"):
        store.edit(sample.id,Edit(revision=0,annotations=[]))
    outside=annotation.model_copy(update={"box":Box(x1=0,y1=0,x2=320,y2=180)})
    with pytest.raises(Exception,match="excede"):
        store.edit(sample.id,Edit(revision=1,annotations=[outside]))
    output=tmp_path/"export.zip"
    store.export(output)
    with ZipFile(output) as exported:
        assert exported.read(f"labels/train/{sample.id}.txt").startswith(b"3 ")
        assert exported.read(f"images/train/{sample.id}.png")==encode(texture())
    reference = store.reference(sample.id, 0)
    store.reject(sample.id)
    assert not reference.exists()
    assert not (store.root/"images"/"train"/f"{sample.id}.png").exists()
    assert store.get(sample.id).status=="rejected"


@pytest.mark.parametrize("format_name",["yolo","voc","coco","folders"])
def test_import_formats_and_normalized_labels(tmp_path, format_name):
    file=encode(texture())
    if format_name=="yolo":
        files={"data.yaml":"names: [billete50]","images/train/item.png":file,"labels/train/item.txt":"0 .5 .5 .5 .5"}
    elif format_name=="voc":
        files={"item.png":file,"item.xml":"<annotation><object><name>billete50</name><bndbox>"
               "<xmin>3</xmin><ymin>3</ymin><xmax>140</xmax><ymax>100</ymax></bndbox></object></annotation>"}
    elif format_name=="coco":
        files={"item.png":file,"annotations.json":json.dumps({
            "images":[{"id":1,"file_name":"item.png"}],
            "categories":[{"id":1,"name":"billete50"}],
            "annotations":[{"image_id":1,"category_id":1,"bbox":[3,5,140,80]}],
        })}
    else:
        files={"banknote_50/item.png":file}
    store=DatasetStore(tmp_path)
    result=import_zip(store,archive(files),permission(),format_name)
    assert result["added"]==1 and result["classes"]=={"banknote_50":1}
    assert store.all()[0].status=="pending"
    assert import_zip(store,archive(files),permission(),format_name)["duplicates"]==1


def test_reject_unsafe_archive_and_unknown_yolo_class(tmp_path):
    store=DatasetStore(tmp_path)
    with pytest.raises(Exception,match="Ruta ZIP"):
        import_zip(store,archive({"../../image.png":encode(texture())}),permission())
    data=archive({"data.yaml":"names: [unknown-label]","images/item.png":encode(texture()),
                  "labels/item.txt":"0 .5 .5 .4 .4"})
    report=import_zip(store,data,permission())
    assert report["rejected"]==1 and not store.all()


def test_orb_shapes_ocr_and_augmentation_use_abstract_fixtures(tmp_path):
    store=DatasetStore(tmp_path)
    sample=store.add(texture(),"abstract.png",permission())
    annotation=Annotation(class_id="banknote_20",box=Box(x1=0,y1=0,x2=310,y2=180),side="front")
    store.edit(sample.id,Edit(revision=0,annotations=[annotation],approved=True))
    store.reference(sample.id,0)
    frame=np.zeros((310,500,3),np.uint8)
    frame[58:238,62:372]=texture()
    results=CashRecognitionService(store).recognize(frame,[(0,0,500,310)],False)
    found=next(item for item in results if item.class_id=="banknote_20")
    assert "orb" in found.methods and found.state=="CANDIDATE"
    assert abs(found.box.x1-62)<18 and abs(found.box.y1-58)<18
    coin=np.zeros((230,320),np.uint8)
    cv2.circle(coin,(80,115),43,230,-1)
    assert any(item.kind=="coin" and item.class_id is None for item in shape_proposals(coin))
    tsv="level\n5\t1\t1\t1\t1\t1\t14\t40\t50\t24\t89\t$20\n"
    assert ocr_candidate(tsv,"banknote",200,80)=="banknote_20"
    assert ocr_candidate(tsv.replace("$20","AB2019"),"banknote",200,80) is None
    interior = annotation.model_copy(update={"box": Box(x1=38,y1=22,x2=260,y2=144)})
    distorted, annotations=augment(texture(),[interior],2)
    assert distorted.shape==texture().shape
    validate_boxes(annotations,310,180)
    assert annotations and annotations[0].box != interior.box


def test_hand_association_and_typed_api_events(tmp_path):
    from types import SimpleNamespace
    box=Box(x1=0,y1=0,x2=40,y2=30)
    item=CashObject(object_id="track",box=box,kind="coin",state="UNKNOWN",methods=["shape"])
    hand=SimpleNamespace(bounding_box=box,person_track_id=2,hand_track_id=1,
                         tracking_session_id="s1",association_status="associated")
    assert associate_hand(item,[hand]).person_track_id==2
    assert associate_hand(item,[hand,hand]).association=="uncertain"
    store=DatasetStore(tmp_path)
    with TestClient(create_app(cash_store=store)) as api:
        assert len(api.get("/api/cash/catalog").json())==15
        assert api.get("/api/cash/status").json()["state"]=="disabled"
        denied=permission().model_dump_json().replace('"authorized":true','"authorized":false')
        headers={"Content-Type":"application/octet-stream"}
        assert api.post("/api/cash/images",params={"acquisition":denied},headers=headers,
                        content=encode(texture())).status_code==422
        with api.websocket_connect("/api/cash/ws") as ws:
            assert ws.receive_json()["status"]["state"]=="disabled"
            response=api.post("/api/cash/images",params={"acquisition":permission().model_dump_json()},
                              headers=headers,content=encode(texture()))
            assert response.status_code==201, response.text
            assert ws.receive_json()["events"][0]["event_type"]=="dataset_sample_added"
        assert api.get("/api/cash/statistics").json()["by_status"]=={"pending":1}


def test_local_ocr_reads_currency_context_without_confirming_a_match():
    engine = Tesseract()
    if not engine.available:
        pytest.skip("OCR local sin instalar.")
    abstract = np.full((160,400,3),255,np.uint8)
    cv2.putText(abstract,"$20",(48,108),cv2.FONT_HERSHEY_SIMPLEX,2.7,(0,0,0),5,cv2.LINE_AA)
    try:
        assert engine.read(abstract,"banknote")=="banknote_20"
    finally:
        engine.close()


def test_model_manifest_rejects_modified_weights_before_load(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "local.pt").write_bytes(b"fixture is not a model")
    (models / "active.json").write_text(json.dumps({
        "weights": "local.pt", "source": "fixture", "license": "test",
        "version": "invalid", "authorized": True, "sha256": "0" * 64,
    }), encoding="utf-8")
    engine = CashRecognitionService(DatasetStore(tmp_path/"dataset"), models)
    engine.recognize(texture(), [], False)
    assert engine.model_version is None and engine.model_error
