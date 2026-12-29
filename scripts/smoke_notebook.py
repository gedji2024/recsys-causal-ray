"""Execute the notebook in tiny CPU mode in a temporary folder and store what ran as evidence."""
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

os.environ.update(SMOKE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
nb = nbformat.read("notebooks/gpu_kaggle.ipynb", 4)
assert all(not c.get("outputs") for c in nb.cells), "the committed notebook must have no outputs"
tmp = tempfile.mkdtemp()
t = time.time()
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": tmp}}).execute()
# the real-data branch of the data cell, run on its own
cwd = os.getcwd()
os.chdir(tmp)
scope = {"SMOKE": False}
exec(next(c.source for c in nb.cells if "windows.npy" in c.source and c.cell_type == "code"
          and "writefile" not in c.source), scope)
real_shape = list(scope["W"].shape)
os.chdir(cwd)
res = json.loads(Path(tmp, "gpu_results.json").read_text())
Path("evidence").mkdir(exist_ok=True)
Path("evidence/notebook_cpu_smoke.json").write_text(json.dumps({
    "what": "CPU smoke test of the code paths, tiny model, synthetic data. NOT a GPU result.",
    "not_covered": ["CUDA, NCCL, float16 GradScaler", "vLLM cell"],
    "movielens_windows_shape": real_shape, "seconds": time.time() - t, **res}, indent=1))
shutil.rmtree(tmp)
print("ok", [r["name"] for r in res["runs"]])
