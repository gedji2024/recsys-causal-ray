#!/bin/bash
# Run the official Triton binary from an extracted image, without Docker. Needs root for chroot.
# usage: run_triton_chroot.sh ROOTFS MODEL_REPO [CPU_LIST]
set -euo pipefail
ROOT=$1; MODELS=$(realpath "$2"); CPUS=${3:-0-2}
exec sudo unshare -m bash -c '
  mount -t proc proc "$0/proc"; mount --rbind /dev "$0/dev"
  mkdir -p "$0/models"; mount --bind "$1" "$0/models"
  exec taskset -c "$2" chroot "$0" /usr/bin/env -i HOME=/root PATH=/opt/tritonserver/bin:/usr/bin:/bin \
    LD_LIBRARY_PATH=/opt/tritonserver/lib:/opt/tritonserver/backends/onnxruntime \
    /opt/tritonserver/bin/tritonserver --model-repository=/models --http-port=8000 --disable-auto-complete-config
' "$ROOT" "$MODELS" "$CPUS"
