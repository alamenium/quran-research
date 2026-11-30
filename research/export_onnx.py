"""Export the CTC branch of the FastConformer to ONNX and quantise it.

Writes research/lite/:
  fastconformer_ctc_fp32.onnx   encoder + CTC head (RNN-T decoder/joint dropped)
  fastconformer_ctc_int8.onnx   dynamic int8 weight quantisation of the above
  frontend.npz                  mel filterbank + window copied from NeMo
  tokenizer.model, vocab.json   SentencePiece model and id->piece map

    ./.venv/bin/python research/export_onnx.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, REPO, RESEARCH, load_model, tokenizer  # noqa: E402

LITE = RESEARCH / "lite"


def main():
    LITE.mkdir(parents=True, exist_ok=True)
    m = load_model()
    fz = m.preprocessor.featurizer
    np.savez(LITE / "frontend.npz",
             fb=fz.fb.detach().cpu().numpy()[0].astype(np.float32),       # [80, 257]
             window=fz.window.detach().cpu().numpy().astype(np.float32),  # [400]
             n_fft=fz.n_fft, hop=fz.hop_length, win=fz.win_length,
             preemph=fz.preemph, guard=float(2 ** -24))
    print("featurizer:", fz.n_fft, fz.hop_length, fz.win_length, fz.preemph,
          fz.log_zero_guard_type, fz.log_zero_guard_value, fz.normalize, fz.pad_value,
          getattr(fz, "stft_pad_amount", None), fz.mag_power)

    fp32 = LITE / "fastconformer_ctc_fp32.onnx"
    if hasattr(m, "set_export_config"):
        m.set_export_config({"decoder_type": "ctc"})
    m.export(str(fp32), check_trace=False)
    print("exported", fp32, fp32.stat().st_size)

    # Two dynamic int8 recipes (weights int8 per output channel, activations
    # quantised at run time). Quantising every op, including the convolutional
    # subsampling stem, changed 3 of 5 probe transcripts and was discarded.
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    g = onnx.load(str(fp32), load_external_data=False)
    stem = [n.name for n in g.graph.node if n.op_type == "Conv" and "pre_encode" in n.name]
    recipes = {
        # int8m: attention and feed-forward MatMuls only
        "int8m": dict(op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=True),
        # int8c: MatMuls + Conformer convolutions, subsampling stem kept fp32
        "int8c": dict(op_types_to_quantize=["MatMul", "Conv"], per_channel=True,
                      nodes_to_exclude=stem),
    }
    for tag, kw in recipes.items():
        out = LITE / f"fastconformer_ctc_{tag}.onnx"
        quantize_dynamic(str(fp32), str(out), weight_type=QuantType.QInt8, **kw)
        print("quantised", out, out.stat().st_size)
    int8 = LITE / "fastconformer_ctc_int8c.onnx"

    tokenizer()  # extracts tokenizer.model into the cache
    shutil.copy(CACHE / "tokenizer.model", LITE / "tokenizer.model")
    shutil.copy(REPO / "data" / "vocab.json", LITE / "vocab.json")

    import onnxruntime as ort
    s = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    print("inputs:", [(i.name, i.shape, i.type) for i in s.get_inputs()])
    print("outputs:", [(o.name, o.shape, o.type) for o in s.get_outputs()])
    json.dump({"inputs": [i.name for i in s.get_inputs()],
               "outputs": [o.name for o in s.get_outputs()]},
              open(LITE / "io.json", "w"))


if __name__ == "__main__":
    main()
