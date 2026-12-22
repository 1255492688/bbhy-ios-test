# -*- coding: utf-8 -*-
"""在 Linux（GitHub Actions ubuntu）上把 ONNX 转成 Core ML .mlpackage。
1) 把 Resize 的 roi 输入置空（手机转换器不支持 roi）
2) coremltools 转 mlprogram
"""
import os, sys

# ---------- 1) patch Resize roi ----------
def read_varint(b, i):
    r = 0; s = 0
    while True:
        x = b[i]; i += 1
        r |= (x & 0x7f) << s
        if not (x & 0x80): return r, i
        s += 7

def enc_varint(v):
    out = bytearray()
    while True:
        x = v & 0x7f
        v >>= 7
        if v: out.append(x | 0x80)
        else: out.append(x); break
    return bytes(out)

def enc_field(f, wt, payload):
    key = enc_varint((f << 3) | wt)
    if wt == 2: return key + enc_varint(len(payload)) + payload
    if wt == 0: return key + enc_varint(payload)
    if wt == 1: return key + payload
    if wt == 5: return key + payload
    raise ValueError(wt)

def parse(b):
    i = 0; n = len(b); out = []
    while i < n:
        key, i = read_varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0: v, i = read_varint(b, i)
        elif wt == 1: v = b[i:i+8]; i += 8
        elif wt == 2:
            ln, i = read_varint(b, i); v = b[i:i+ln]; i += ln
        elif wt == 5: v = b[i:i+4]; i += 4
        else: raise ValueError("wt %d" % wt)
        out.append((f, wt, v))
    return out

def fix_node(v):
    nf = parse(v)
    op = None; inputs = []
    for f, wt, x in nf:
        if f == 4 and wt == 2: op = x.decode('utf8', 'replace')
        if f == 1 and wt == 2: inputs.append(x)
    if op == 'Resize' and len(inputs) >= 3 and inputs[1]:
        inputs[1] = b''
        print("fixed Resize roi")
    out = bytearray(); wrote = False
    for f, wt, x in nf:
        if f == 1 and wt == 2:
            if not wrote:
                for inp in inputs: out += enc_field(1, 2, inp)
                wrote = True
        else:
            out += enc_field(f, wt, x)
    return bytes(out)

def patch_model(path_in, path_out):
    model = parse(open(path_in, 'rb').read())
    out = bytearray()
    for f, wt, v in model:
        if f == 7 and wt == 2:
            gf = parse(v); gout = bytearray()
            for f2, wt2, x in gf:
                if f2 == 1 and wt2 == 2: gout += enc_field(1, 2, fix_node(x))
                else: gout += enc_field(f2, wt2, x)
            out += enc_field(7, 2, bytes(gout))
        else:
            out += enc_field(f, wt, v)
    open(path_out, 'wb').write(bytes(out))
    print("patched ->", path_out, os.path.getsize(path_out))

patch_model("model.onnx", "model_fixed.onnx")

# ---------- 2) coremltools convert ----------
import coremltools as ct
print("coremltools", ct.__version__)
ml = ct.convert(
    "model_fixed.onnx",
    source="onnx",
    convert_to="mlprogram",
    minimum_deployment_target=ct.target.iOS15,
    inputs=[ct.TensorType(name="images", shape=(1, 3, 256, 256), dtype=float)],
    compute_precision=ct.precision.FLOAT16,
)
os.makedirs("ios", exist_ok=True)
ml.save("ios/Model.mlpackage")
print("saved ios/Model.mlpackage")
