import numpy as np
import pytest
from fastapi.testclient import TestClient

from rcr.export import export, parity, triton_repo
from rcr.recsys import SASRec
from rcr.serving import PATH, simple_app


@pytest.fixture(scope="module")
def onnx(tmp_path_factory):
    p = tmp_path_factory.mktemp("m") / "model.onnx"
    m = export(SASRec(100, d=16, layers=1), p)
    return m, p


def req(x):
    return {"inputs": [{"name": "seq", "shape": list(x.shape), "datatype": "INT64", "data": x.ravel().tolist()}]}


def test_onnx_matches_pytorch_for_other_batch_sizes(onnx):
    m, p = onnx
    for b in (1, 7):
        x = np.random.default_rng(b).integers(0, 101, (b, 50))
        same, diff = parity(m, p, x)
        assert same and diff < 1e-4


def test_api_accepts_good_and_rejects_bad(onnx):
    m, p = onnx
    c = TestClient(simple_app(str(p)))
    x = np.zeros((2, 50), dtype=int)
    x[:, -3:] = [[1, 2, 3], [4, 5, 6]]
    r = c.post(PATH, json=req(x))
    assert r.status_code == 200 and r.json()["outputs"][0]["shape"] == [2, 10]
    for bad in (req(x[:, :10]), req(-x), {"inputs": []}, {}):
        assert c.post(PATH, json=bad).status_code == 400


def test_triton_layout(onnx, tmp_path):
    triton_repo(onnx[1], tmp_path, 50)
    assert (tmp_path / "sasrec/1/model.onnx").exists()
    cfg = (tmp_path / "sasrec/config.pbtxt").read_text()
    assert 'backend: "onnxruntime"' in cfg and "dims: [ -1, 50 ]" in cfg
