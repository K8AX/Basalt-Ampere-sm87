#!/usr/bin/env python3
"""Swap the FP8 weights of a Gemma 4 pack for the weights of an i-quant GGUF, without requantizing.

    gemma4_iq_repack.py FP8_PACK.basalt MODEL.gguf OUT.basalt

Tokenizer and settings come from the FP8 pack. Every tensor is copied byte for byte except Q4_0, rewritten as Q8_0,
which holds each Q4_0 value exactly."""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import model_file as M
from gguf_reader import GGUFFile

Q4_0, Q8_0 = 2, 8


def q4_to_q8(raw: bytes) -> bytes:
    b = np.frombuffer(raw, np.uint8).reshape(-1, 18)
    out = np.empty((len(b), 34), np.uint8)
    out[:, :2] = b[:, :2]                                     # the same fp16 scale
    out[:, 2:18] = ((b[:, 2:] & 15).astype(np.int8) - 8).view(np.uint8)
    out[:, 18:] = ((b[:, 2:] >> 4).astype(np.int8) - 8).view(np.uint8)
    return out.tobytes()


def sections(path):
    with open(path, "rb") as f:
        head = f.read(M.HEADER_BYTES)
        magic, version, n, _, _, extra, _, _ = M.HEADER.unpack_from(head)
        if magic != M.MAGIC or extra:
            sys.exit(f"{path}: not a one-file basalt pack")
        out = {}
        for i in range(n):
            name, off, size, *_ = M.ENTRY.unpack_from(head, M.HEADER.size + i * M.ENTRY.size)
            out[name.rstrip(b"\0").decode()] = (off, size)
    return out


def main(pack, gguf_path, out):
    secs = sections(pack)
    with open(pack, "rb") as f:
        f.seek(secs["meta"][0])
        meta = json.loads(f.read(secs["meta"][1]))
    g = GGUFFile(pathlib.Path(gguf_path))
    src = {t.name: t for t in g.tensors}
    base = g.data_start

    names = [n for n in meta["tensors"] if not n.endswith(".scale") and n != "output.weight"]  # the head is tied
    tens, parts = {}, []
    for n in names:
        key = n[:-len("layer_scalar")] + "layer_output_scale.weight" if n.endswith("layer_scalar") else n
        if key not in src:
            sys.exit(f"the GGUF has no tensor {key}")
        t = src[key]
        size, kind, label = t.expected_bytes(), t.type_id, t.type_name
        want = int(np.prod(meta["tensors"][n]["shape"]))
        if size is None or t.elements != want:
            sys.exit(f"{key}: {t.elements} values, the pack expects {want}")
        at = base + t.offset
        if kind == Q4_0:
            with open(gguf_path, "rb") as f:
                f.seek(at)
                data = q4_to_q8(f.read(size))
            kind, label, size = Q8_0, "Q8_0", len(data)
            parts.append(data)
        else:
            parts.append((str(gguf_path), at, size))
        tens[n] = {"type": label, "type_id": kind, "shape": [int(x) for x in t.shape], "bytes": size}

    w = M.ModelWriter(out, exclusive=True)
    for name, (off, size) in secs.items():
        if name == "gguf":
            for n, o in zip(names, w.add_parts("gguf", parts)):
                tens[n]["offset"] = o
        elif name != "meta" and not name.endswith("/mmproj"):
            w.add_file(name, pack, off, size)
    meta["tensors"] = tens
    meta["weights_from"] = pathlib.Path(gguf_path).name
    w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
    w.close()
    print(f"done: {len(tens)} tensors, {pathlib.Path(out).stat().st_size / 2**30:.2f} GiB -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
