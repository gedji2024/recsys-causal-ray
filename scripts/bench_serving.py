"""Same ONNX file, same bytes, same closed-loop load against each server.

Servers are pinned to cores 0-2 with two single-thread model instances; the client runs on core 3.
usage: bench_serving.py --triton-root PATH   (omit to skip Triton)
"""
import argparse
import asyncio
import json
import os
import signal
import subprocess
import time

import aiohttp
import httpx
import numpy as np

from rcr.data import ART, RESULTS, save_json
from rcr.serving import PATH, session

PORTS = {"simple": 8101, "ray": 8102, "ray_batch": 8103, "triton": 8000}


def start(kind, root):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": "src"}
    if kind == "triton":
        cmd = ["scripts/run_triton_chroot.sh", root, "triton_models", "0-2"]
    else:
        cmd = ["taskset", "-c", "0-2", "python", "scripts/serve.py", kind, str(PORTS[kind])]
    logdir = ART / "server_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    p = subprocess.Popen(cmd, env=env, stdout=open(logdir / f"{kind}.log", "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    while time.time() - t < 120:
        try:
            if httpx.get(f"http://127.0.0.1:{PORTS[kind]}/v2/health/ready").status_code == 200:
                return p, time.time() - t
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"{kind} did not start, see {logdir}")


def stop(kind, p):
    if kind == "triton":
        subprocess.run(["sudo", "pkill", "-x", "tritonserver"], check=False)
    else:
        os.killpg(p.pid, signal.SIGINT)
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
    if kind.startswith("ray"):
        subprocess.run(["ray", "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


async def load(url, bodies, conc, seconds):
    lat, err, pos = [], 0, 0
    head = {"Content-Type": "application/json", "Accept-Encoding": "identity"}   # Triton would gzip, the others not
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=conc)) as s:
        end = time.perf_counter() + seconds

        async def user():
            nonlocal err, pos
            while time.perf_counter() < end:
                b = bodies[pos % len(bodies)]
                pos += 1
                t = time.perf_counter()
                async with s.post(url, data=b, headers=head) as r:
                    await r.read()
                    if r.status == 200:
                        lat.append(time.perf_counter() - t)
                    else:
                        err += 1
        t0, c0 = time.perf_counter(), time.process_time()
        await asyncio.gather(*(user() for _ in range(conc)))
        wall = time.perf_counter() - t0
    return np.array(lat) * 1e3, err, wall, (time.process_time() - c0) / wall


def body(x):
    return json.dumps({"inputs": [{"name": "seq", "shape": list(x.shape), "datatype": "INT64",
                                   "data": x.ravel().tolist()}]}).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triton-root")
    ap.add_argument("--seconds", type=float, default=8)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    os.sched_setaffinity(0, {3})
    seqs = np.load(ART / "requests.npy")
    shapes = {1: [body(seqs[i:i + 1]) for i in range(len(seqs))],
              32: [body(seqs[i:i + 32]) for i in range(0, len(seqs) - 32, 32)]}
    ri, rs = session(str(ART / "model.onnx")).run(None, {"seq": seqs[:256]})
    kinds = ["simple", "ray", "ray_batch"] + (["triton"] if a.triton_root else [])
    raw, rows, meta = {}, [], {}
    for rep in range(a.repeats):
        for kind in kinds[rep % len(kinds):] + kinds[:rep % len(kinds)]:   # rotate the order
            p, up = start(kind, a.triton_root)
            try:
                url = f"http://127.0.0.1:{PORTS[kind]}{PATH}"
                same, diff = True, 0.0
                for i in range(256):
                    o = {x["name"]: np.array(x["data"]) for x in httpx.post(url, content=shapes[1][i]).json()["outputs"]}
                    same &= bool((o["items"] == ri[i]).all())
                    diff = max(diff, float(np.abs(o["scores"] - rs[i]).max()))
                who = httpx.get(f"http://127.0.0.1:{PORTS[kind]}/v2").json() if kind == "triton" else {}
                meta.setdefault(kind, []).append({"startup_s": up, "reported": who.get("version"), "same_top10_256_requests": same,
                                                  "max_abs_score_diff": diff})
                for bs, conc in ((1, 1), (1, 8), (1, 32), (32, 4)):
                    asyncio.run(load(url, shapes[bs], conc, 2))   # warm-up, discarded
                    lat, err, wall, cpu = asyncio.run(load(url, shapes[bs], conc, a.seconds))
                    raw[f"{kind}_b{bs}_c{conc}_r{rep}"] = lat.astype("float32")
                    q = np.percentile(lat, [50, 95, 99])
                    rows.append({"server": kind, "batch": bs, "concurrency": conc, "repeat": rep, "requests": len(lat),
                                 "errors": err, "rps": len(lat) / wall, "p50_ms": q[0], "p95_ms": q[1], "p99_ms": q[2],
                                 "client_cpu": cpu})
                    print(rows[-1], flush=True)
            finally:
                stop(kind, p)
    summary = {}
    for r in rows:
        summary.setdefault(f"batch {r['batch']}, concurrency {r['concurrency']}", {}).setdefault(r["server"], []).append(r)
    summary = {k: {s: {m: float(np.median([r[m] for r in v])) for m in ("rps", "p50_ms", "p95_ms", "p99_ms", "client_cpu")}
                   | {"errors": sum(r["errors"] for r in v)} for s, v in d.items()} for k, d in summary.items()}
    save_json("serving_benchmark.json", {"servers": meta, "summary_median_of_repeats": summary, "runs": rows,
                                         "pinning": "servers on cores 0-2, client on core 3"})
    np.savez_compressed(RESULTS / "serving_latencies_ms.npz", **raw)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
