"""Download the YOLOP road-segmentation model and verify its checksum."""

import hashlib
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/hustvl/YOLOP/main/weights/yolop-320-320.onnx"
SHA256 = "86d6e8b6dfdef195c061e9bcad82d9487bb5ee1ac4a1cf9a3dc4736657a07369"

target = Path(__file__).resolve().parent.parent / "weights" / "yolop-320.onnx"
data = urllib.request.urlopen(URL, timeout=120).read()
digest = hashlib.sha256(data).hexdigest()
if digest != SHA256:
    raise SystemExit(f"Checksum mismatch: {digest}")
target.parent.mkdir(exist_ok=True)
target.write_bytes(data)
print(target)
