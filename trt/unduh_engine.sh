#!/bin/bash
# Unduh engine TensorRT fp16 siap pakai (GitHub Release) alih-alih membangunnya sendiri (trt/bangun_engine.sh).
# Engine hanya jalan di perangkat dan versi TensorRT yang sama dengan tempat ia dibangun; skrip ini menolak bila
# tidak cocok. Engine yang tetap gagal dimuat tidak merusak apa pun: layanan.py kembali ke PyTorch.
#   bash trt/unduh_engine.sh
set -e
cd "$(dirname "$0")"
TAG="trt-v0.1.0-orin-nano-jp6.2.1"
URL="https://github.com/riset-talasemia-ugm/rbc-model-jetson/releases/download/$TAG"
NAMA="cellpose_prune30_fp16.engine"
# Dibangun di: Jetson Orin Nano Developer Kit, JetPack 6.2.1 (L4T R36.4.7), TensorRT 10.3.0, CUDA 12.6.
PAPAN_PERLU="orin-nano"
TRT_PERLU="10.3.0"

PAPAN=$(sed -n 's/.*BOARD: \([^ ,]*\).*/\1/p' /etc/nv_tegra_release 2>/dev/null)
TRT=$(python3 -c "import tensorrt; print(tensorrt.__version__)" 2>/dev/null || echo "tidak ada")
if [ "$PAPAN" != "$PAPAN_PERLU" ] || [ "$TRT" != "$TRT_PERLU" ]; then
    # Engine TensorRT hanya bisa dimuat oleh versi TensorRT yang persis sama dan GPU yang sama.
    echo "Tidak cocok: papan '$PAPAN' (perlu $PAPAN_PERLU), TensorRT $TRT (perlu $TRT_PERLU)."
    echo "Bangun sendiri: bash trt/bangun_engine.sh"
    exit 1
fi

if [ -f "$NAMA" ] && sha256sum -c --quiet SHA256SUMS_ENGINE 2>/dev/null; then
    echo "ada: $NAMA"
else
    echo "unduh: $NAMA (±480 MB)"
    curl -fL --retry 3 -o "$NAMA" "$URL/$NAMA"
fi
tr -d '\r' < SHA256SUMS_ENGINE | sha256sum -c
