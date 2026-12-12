#!/bin/bash
# Bangun engine TensorRT fp16 untuk jaringan Cellpose prune30, DI PERANGKAT YANG AKAN MEMAKAINYA (engine terikat pada
# GPU dan versi TensorRT). Orin Nano 8 GB: ±2 menit, perlu ±4 GB RAM bebas: tutup aplikasi capture dan browser dulu.
#   source ~/venv-model/bin/activate && bash trt/bangun_engine.sh
set -e
cd "$(dirname "$0")"
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
python -c "import onnx, onnxconverter_common" 2>/dev/null || pip install onnx onnxconverter-common

[ -f cellpose_prune30.onnx ] || python ekspor_onnx.py
python ke_fp16.py
# --stronglyTyped: tipe persis seperti ONNX fp16 (normalisasi tetap fp32). Dari ONNX fp32 dengan --fp16 kehabisan
# memori di Orin Nano. --skipInference: memuat ulang engine di proses yang sama juga kehabisan memori; berkas tetap jadi.
"$TRTEXEC" --onnx=cellpose_prune30_fp16.onnx --stronglyTyped \
    --minShapes=x:1x3x256x256 --optShapes=x:4x3x256x256 --maxShapes=x:4x3x256x256 \
    --memPoolSize=workspace:512M --saveEngine=cellpose_prune30_fp16.engine --skipInference > bangun_fp16.log 2>&1 \
    || { tail -20 bangun_fp16.log; exit 1; }
grep -E "Engine built" bangun_fp16.log
ls -la cellpose_prune30_fp16.engine
echo "Cek: python trt/cek_trt.py --gambar <folder contoh> --acuan trt/acuan_fp32.json --buat-acuan --fp32  (sekali)"
echo "     python trt/cek_trt.py --gambar <folder contoh> --acuan trt/acuan_fp32.json --engine trt/cellpose_prune30_fp16.engine"
