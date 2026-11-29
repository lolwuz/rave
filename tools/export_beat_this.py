"""Export the Beat This! beat/downbeat tracker (CPJKU, ISMIR 2024, MIT licence) to ONNX
so RAVE can run it with onnxruntime only (no PyTorch at runtime).

Needs a throw-away environment with the PyTorch package:
    python -m venv bt_env
    bt_env\\Scripts\\pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    bt_env\\Scripts\\pip install beat_this onnx onnxscript
    bt_env\\Scripts\\python tools\\export_beat_this.py [final0|small0]

Writes models/beat_this.onnx: input "spect" (1, 1500, 128) log-mel frames at 50 fps,
outputs "beat" and "downbeat" logits (1, 1500).
"""
import os
import sys

import torch
from beat_this.inference import load_model

CKPT = sys.argv[1] if len(sys.argv) > 1 else "final0"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "beat_this.onnx")


class Wrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, spect):
        out = self.m(spect)
        return out["beat"], out["downbeat"]


model = Wrap(load_model(CKPT, "cpu")).eval()
dummy = torch.zeros(1, 1500, 128)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with torch.no_grad():
    torch.onnx.export(model, (dummy,), OUT, input_names=["spect"], output_names=["beat", "downbeat"],
                      opset_version=17, dynamo=False)
print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")
