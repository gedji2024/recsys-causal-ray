# Data goes to $RCR_DATA (default ./data) and is never committed. Order matters: later steps read earlier results.
export PYTHONPATH := src
export RCR_ARTIFACTS ?= artifacts
TRITON_ROOT ?= $(HOME)/triton-rootfs

install:        ; pip install -r requirements.txt
test:           ; pytest -q
recsys:         ; python scripts/tune_recsys.py && python scripts/final_recsys.py
ope:            ; python scripts/run_ope.py
# one fresh Ray per part
bench-ray:      ; python scripts/bench_ray.py --cases data && python scripts/bench_ray.py --cases train && python scripts/bench_ray.py --cases tune
# needs root (chroot) and about 8 GB of disk; layer list for tag 26.12-py3
triton-image:   ; sudo python3 scripts/fetch_triton_rootfs.py --dest $(TRITON_ROOT) --skip c0f4f59f4b20 f3d973f9f4b9 a5e261d3833c
bench-serving:  ; python scripts/bench_serving.py --triton-root $(TRITON_ROOT)
ppo-reference:  ; python scripts/write_ppo_reference.py
ppo:            ; python scripts/ppo_all.py
ppo-partial:    ; python scripts/ppo_partial.py
report:         ; python scripts/report.py
notebook:       ; python scripts/make_notebook.py && python scripts/smoke_notebook.py
.PHONY: install test recsys ope bench-ray triton-image bench-serving ppo-reference ppo ppo-partial report notebook
