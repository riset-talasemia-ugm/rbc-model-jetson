"""ONNX fp32 -> fp16 (bobot dan operasi), masukan/keluaran tetap fp32; normalisasi dan softmax tetap fp32.

    python trt/ke_fp16.py      # trt/cellpose_prune30.onnx -> trt/cellpose_prune30_fp16.onnx

Alasan: membangun engine dari ONNX fp32 dengan --fp16 kehabisan memori di Orin Nano 8 GB (Myelin memegang salinan
bobot fp32 dan fp16 sekaligus). Dengan bobot fp16 di berkas dan trtexec --stronglyTyped, TensorRT memakai tipe persis
seperti di ONNX. LayerNorm (nn.LayerNorm dan LayerNorm2d SAM yang ditulis manual: ReduceMean/Pow/Sqrt) dan Softmax
dibiarkan fp32 supaya tidak overflow (peringatan TensorRT "layernorm ... FP16 ... may cause overflow").
"""
from pathlib import Path

import onnx
from onnxconverter_common import float16

DIR = Path(__file__).resolve().parent
TETAP_FP32 = ["LayerNormalization", "ReduceMean", "Pow", "Sqrt", "Softmax"]  # Div tidak: dipakai juga di koordinat rel-pos (tipe campur)


def main(masuk: Path = DIR / "cellpose_prune30.onnx", keluar: Path = DIR / "cellpose_prune30_fp16.onnx"):
    m = onnx.load(str(masuk))
    m16 = float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=TETAP_FP32,
                                           disable_shape_infer=False)
    onnx.save(m16, str(keluar))
    print(f"{keluar} ({keluar.stat().st_size / 2**20:.0f} MB); fp32 tetap untuk {TETAP_FP32}")


if __name__ == "__main__":
    main()
