import pytest

pytestmark = pytest.mark.ray
ray = pytest.importorskip("ray")


def test_ray_serve_answers_like_the_plain_server(tmp_path):
    import os

    import httpx
    import numpy as np
    from fastapi.testclient import TestClient
    from ray import serve

    from rcr.export import export
    from rcr.recsys import SASRec
    from rcr.serving import PATH, ray_app, simple_app
    p = tmp_path / "model.onnx"
    export(SASRec(100, d=16, layers=1), p)
    x = np.random.default_rng(0).integers(1, 101, (3, 50))
    q = {"inputs": [{"name": "seq", "shape": [3, 50], "datatype": "INT64", "data": x.ravel().tolist()}]}
    want = TestClient(simple_app(str(p))).post(PATH, json=q).json()
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False, object_store_memory=100_000_000,
             runtime_env={"env_vars": {"PYTHONPATH": os.path.abspath("src")}})
    try:
        serve.start(http_options={"host": "127.0.0.1", "port": 8190})
        for batching in (False, True):
            serve.run(ray_app(str(p), replicas=1, batching=batching))
            got = httpx.post(f"http://127.0.0.1:8190{PATH}", json=q, timeout=30).json()
            assert got["outputs"][0] == want["outputs"][0]
            assert np.allclose(got["outputs"][1]["data"], want["outputs"][1]["data"], atol=1e-4)
            assert httpx.post(f"http://127.0.0.1:8190{PATH}", json={}, timeout=30).status_code == 400
    finally:
        serve.shutdown()
        ray.shutdown()
