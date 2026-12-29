"""Stream the official Triton image from NGC (anonymous pull) into a root filesystem.

For machines without Docker. Layers are verified against their sha256 digest. Large
GPU-only layers (CUDA math libraries, cuDNN, TensorRT) and the backends other than
onnxruntime are skipped, because CPU inference does not load them. The binaries that
do run are the unmodified official ones. If Docker is available, prefer:

    docker run --rm -p8000:8000 -v $PWD/triton_models:/models \
        nvcr.io/nvidia/tritonserver:26.12-py3 tritonserver --model-repository=/models
"""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

REPO = "nvidia/tritonserver"
BASE = f"https://nvcr.io/v2/{REPO}/"
ACCEPT = ",".join([
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
])
GPU_ONLY = ("CUBLAS_VERSION", "CUDNN_VERSION", "TENSORRT_VERSION", "TRT_VERSION")


def token():
    url = f"https://nvcr.io/proxy_auth?scope=repository:{REPO}:pull"
    return json.load(urllib.request.urlopen(url))["token"]


def get(path, accept=None):
    headers = {"Authorization": "Bearer " + token()}
    if accept:
        headers["Accept"] = accept
    return urllib.request.urlopen(urllib.request.Request(BASE + path, headers=headers))


class Hashing:
    def __init__(self, raw):
        self.raw, self.h = raw, hashlib.sha256()

    def read(self, n=-1):
        b = self.raw.read(n)
        self.h.update(b)
        return b


def keep(name):
    parts = name.lstrip("./").split("/")
    if parts[:3] == ["opt", "tritonserver", "backends"] and len(parts) > 3:
        return parts[3] == "onnxruntime"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="26.12-py3")
    ap.add_argument("--dest", required=True)
    ap.add_argument("--skip", nargs="*", default=[], help="layer digest prefixes to skip")
    ap.add_argument("--manifest-out", default="results/triton_image.json")
    a = ap.parse_args()
    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    m = json.load(get("manifests/" + a.tag, ACCEPT))
    digest = None
    if "manifests" in m:
        digest = next(x["digest"] for x in m["manifests"] if x["platform"]["architecture"] == "amd64")
        m = json.load(get("manifests/" + digest, ACCEPT))
    kept, skipped = [], []
    for layer in m["layers"]:
        d = layer["digest"].split(":")[1]
        if any(d.startswith(s) for s in a.skip):
            skipped.append({"digest": d, "bytes": layer["size"]})
            print("skip", d[:12], layer["size"], flush=True)
            continue
        src = Hashing(get("blobs/" + layer["digest"]))
        with tarfile.open(fileobj=src, mode="r|*") as t:
            for mem in t:
                base = os.path.basename(mem.name)
                target = dest / mem.name
                if base == ".wh..wh..opq":
                    if target.parent.exists():
                        for c in target.parent.iterdir():
                            shutil.rmtree(c) if c.is_dir() and not c.is_symlink() else c.unlink()
                    continue
                if base.startswith(".wh."):
                    v = target.parent / base[4:]
                    if v.is_symlink() or v.is_file():
                        v.unlink()
                    elif v.is_dir():
                        shutil.rmtree(v)
                    continue
                if mem.isdev() or not keep(mem.name):
                    continue
                if (target.is_symlink() or target.is_file()) and not mem.isdir():
                    target.unlink()
                t.extract(mem, dest, filter="fully_trusted")
        while src.read(1 << 20):
            pass
        assert src.h.hexdigest() == d, f"digest mismatch for {d}"
        kept.append({"digest": d, "bytes": layer["size"]})
        print("ok", d[:12], layer["size"], flush=True)
    Path(a.manifest_out).write_text(json.dumps({
        "image": f"nvcr.io/{REPO}:{a.tag}", "amd64_digest": digest,
        "layers_extracted_and_verified": kept, "layers_skipped": skipped}, indent=1))


if __name__ == "__main__":
    main()
