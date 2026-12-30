import json, pathlib, sys
sys.path.insert(0, "tools")
import model_file as M
from gguf_reader import GGUFFile

SRC_PACK = "/mnt/Stuff/Models/e4b-iq3s-vision.basalt"
SRC_MTP  = "/mnt/Stuff/Models/Gemma4E4B/mtp-ggml-model-bf16.gguf"
OUT_PACK = "/mnt/Stuff/Models/e4b-iq3s-vision-mtp.basalt"

MAP = {
    "output_norm.weight": "assistant.output_norm.weight",
    "token_embd.weight": "assistant.head.weight",
    "nextn.pre_projection.weight": "assistant.pre_proj.weight",
    "nextn.post_projection.weight": "assistant.post_proj.weight",
}
TYPE_ID = {"F32": 0, "F16": 1, "BF16": 30}
TYPE_B  = {"F32": 4, "F16": 2, "BF16": 2}

def map_name(n: str) -> str | None:
    if n in MAP:
        return MAP[n]
    if n.startswith("blk."):
        if n.endswith(".layer_output_scale.weight"):
            return "assistant." + n[:-len(".layer_output_scale.weight")] + ".layer_scalar"
        return "assistant." + n
    return None

def align32(x: int) -> int:
    return (x + 31) & ~31

# Read existing pack header & sections
with open(SRC_PACK, "rb") as f:
    head = f.read(M.HEADER_BYTES)
    _, _, n, *_ = M.HEADER.unpack_from(head)
    secs = []
    sec_map = {}
    for i in range(n):
        name_b, off, size, *_ = M.ENTRY.unpack_from(head, M.HEADER.size + i * M.ENTRY.size)
        name = name_b.rstrip(b"\0").decode()
        secs.append((name, off, size))
        sec_map[name] = (off, size)
    moff, msize = sec_map["meta"]
    f.seek(moff)
    meta = json.loads(f.read(msize))

# Read MTP GGUF and pack selected tensors into raw aligned bytes
g = GGUFFile(pathlib.Path(SRC_MTP))
md = getattr(g, "metadata", getattr(g, "meta", getattr(g, "kvs", {})))
blob = bytearray()
added = 0
with open(SRC_MTP, "rb") as mf:
    for t in g.tensors:
        dst = map_name(t.name)
        if dst is None:
            continue
        assert t.type_name in TYPE_ID, f"unexpected type {t.type_name} for {t.name}"
        off = align32(len(blob))
        if off > len(blob):
            blob.extend(b"\0" * (off - len(blob)))
        nbytes = 1
        for d in t.shape:
            nbytes *= int(d)
        nbytes *= TYPE_B[t.type_name]
        mf.seek(g.data_start + t.offset)
        raw = mf.read(nbytes)
        assert len(raw) == nbytes, f"short read for {t.name}"
        blob.extend(raw)
        meta["tensors"][dst] = {
            "type": t.type_name,
            "type_id": TYPE_ID[t.type_name],
            "shape": [int(d) for d in t.shape],
            "bytes": nbytes,
            "offset": off,
            "section": "assistant",
        }
        added += 1

# Add gemma4.assistant.* metadata
kv = meta["gguf_kv"]
kv["gemma4.assistant.block_count"] = int(md["gemma4-assistant.block_count"])
kv["gemma4.assistant.embedding_length"] = int(md["gemma4-assistant.embedding_length"])
kv["gemma4.assistant.feed_forward_length"] = int(md["gemma4-assistant.feed_forward_length"])
kv["gemma4.assistant.attention.head_count"] = int(md["gemma4-assistant.attention.head_count"])
kv["gemma4.assistant.attention.sliding_window_pattern"] = list(md["gemma4-assistant.attention.sliding_window_pattern"])
kv["gemma4.assistant.draft_tokens"] = int(md.get("gemma4-assistant.nextn_predict_layers", 4))

print(f"Packed {added} assistant tensors ({len(blob) / (1024*1024):.1f} MiB)")

w = M.ModelWriter(OUT_PACK)
for name, off, size in secs:
    if name == "meta":
        continue
    w.add_file(name, SRC_PACK, off, size)
w.add_bytes("assistant", bytes(blob))
w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
w.close()
print(f"Wrote {OUT_PACK}")
