"""ONNX export and the Triton model repository layout."""
import shutil
from pathlib import Path

import numpy as np
import torch

from rcr.recsys import TopK

CONFIG = """name: "sasrec"
backend: "onnxruntime"
max_batch_size: 0
input [ {{ name: "seq", data_type: TYPE_INT64, dims: [ -1, {L} ] }} ]
output [
  {{ name: "items", data_type: TYPE_INT64, dims: [ -1, {k} ] }},
  {{ name: "scores", data_type: TYPE_FP32, dims: [ -1, {k} ] }}
]
instance_group [ {{ count: {inst}, kind: KIND_CPU }} ]
parameters [
  {{ key: "intra_op_thread_count" value: {{ string_value: "1" }} }},
  {{ key: "inter_op_thread_count" value: {{ string_value: "1" }} }}
]
"""


def export(model, path, k=10):
    model = TopK(model.eval(), k).eval()
    L = model.model.max_len
    ex = torch.ones(2, L, dtype=torch.long)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (ex,), str(path), input_names=["seq"], output_names=["items", "scores"],
                      dynamic_shapes={"seq": {0: torch.export.Dim("batch", min=1, max=512)}},
                      dynamo=True, external_data=False, opset_version=18)
    return model


def parity(model, path, seqs):
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    i, v = s.run(None, {"seq": seqs})
    with torch.no_grad():
        ti, tv = model(torch.from_numpy(seqs))
    return bool((i == ti.numpy()).all()), float(np.abs(v - tv.numpy()).max())


def triton_repo(onnx_path, root, L, k=10, instances=2):
    d = Path(root) / "sasrec" / "1"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx_path, d / "model.onnx")
    (d.parent / "config.pbtxt").write_text(CONFIG.format(L=L, k=k, inst=instances))
