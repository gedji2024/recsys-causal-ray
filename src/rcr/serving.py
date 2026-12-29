"""The same scoring endpoint behind a plain FastAPI process and behind Ray Serve.

Both speak the request/response JSON of the KServe v2 protocol, which is what Triton exposes, so one
load generator can drive all three servers with identical bytes.
"""
import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fastapi import FastAPI, HTTPException, Request

PATH = "/v2/models/sasrec/infer"
ONNX = os.environ.get("RCR_ONNX", "artifacts/model.onnx")
WORKERS = int(os.environ.get("RCR_WORKERS", "2"))


def session(path=ONNX):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def parse(body, L, n_items):
    try:
        x = body["inputs"][0]
        a = np.asarray(x["data"], dtype=np.int64).reshape(x["shape"])
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise HTTPException(400, f"bad request: {e}") from e
    if a.ndim != 2 or a.shape[1] != L or not 1 <= len(a) <= 512 or a.min() < 0 or a.max() > n_items:
        raise HTTPException(400, f"seq must be (batch, {L}) with ids in [0, {n_items}]")
    return a


def render(items, scores):
    return {"model_name": "sasrec", "model_version": "1", "outputs": [
        {"name": "items", "datatype": "INT64", "shape": list(items.shape), "data": items.ravel().tolist()},
        {"name": "scores", "datatype": "FP32", "shape": list(scores.shape), "data": scores.ravel().tolist()}]}


def limits():
    return int(os.environ.get("RCR_MAX_LEN", "50")), int(os.environ.get("RCR_N_ITEMS", "10000000"))


def simple_app(path=ONNX):
    app, sess, pool = FastAPI(), session(path), ThreadPoolExecutor(WORKERS)
    L, n = limits()

    @app.get("/v2/health/ready")
    def ready():
        return {}

    @app.post(PATH)
    async def infer(req: Request):
        a = parse(await req.json(), L, n)
        i, s = await asyncio.get_running_loop().run_in_executor(pool, lambda: sess.run(None, {"seq": a}))
        return render(i, s)
    return app


def ray_app(path=ONNX, replicas=WORKERS, batching=False):
    from ray import serve
    api = FastAPI()
    L, n = limits()

    @serve.deployment(num_replicas=replicas, ray_actor_options={"num_cpus": 1}, max_ongoing_requests=64)
    @serve.ingress(api)
    class Scorer:
        def __init__(self):
            self.sess = session(path)

        @api.get("/v2/health/ready")
        def ready(self):
            return {}

        @serve.batch(max_batch_size=32, batch_wait_timeout_s=0.002)
        async def many(self, xs):
            i, s = self.sess.run(None, {"seq": np.concatenate(xs)})
            cut = np.cumsum([len(x) for x in xs])[:-1]
            return list(zip(np.split(i, cut), np.split(s, cut), strict=True))

        @api.post(PATH)
        async def infer(self, req: Request):
            a = parse(await req.json(), L, n)
            i, s = await self.many(a) if batching else self.sess.run(None, {"seq": a})
            return render(i, s)
    return Scorer.bind()
