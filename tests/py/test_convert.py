"""Zero-GPU tests for the .scoria binary pack format (C++ Pack + convert/scoria_pack.py)."""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCORIA_INFO = ROOT / "build" / "scoria-info"

MAGIC = b"SCORIA\x00\x01"
PREFIX = struct.Struct("<8sQQ")
ALIGN = 256
DATA_ALIGN = 4096


def _align(n, a=ALIGN):
    return (n + a - 1) // a * a


def _write_minimal_pack(path: Path, tensors, extra_header=None, magic=MAGIC):
    """Write a valid .scoria v1 pack using pure stdlib (no numpy/torch)."""
    off = 0
    hdr_tensors = []
    blobs = []
    for t in tensors:
        parts_meta = {}
        for pname, raw in t["parts"].items():
            parts_meta[pname] = [off, len(raw)]
            blobs.append((off, raw))
            off = _align(off + len(raw), ALIGN)
        hdr_tensors.append({
            "name": t["name"],
            "enc": t["enc"],
            "shape": t["shape"],
            "res": t.get("res", "gpu"),
            "parts": parts_meta,
        })
    hdr = {"version": 1, "config": {}, "tensors": hdr_tensors}
    if extra_header:
        hdr.update(extra_header)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    data_start = _align(PREFIX.size + len(hb), DATA_ALIGN)
    total = data_start + off
    with open(path, "wb") as f:
        f.truncate(total)
        f.seek(0)
        f.write(PREFIX.pack(magic, len(hb), data_start))
        f.write(hb)
        for po, raw in blobs:
            f.seek(data_start + po)
            f.write(raw)
    return data_start, total


# ---------------------------------------------------------------- pure-Python + C++ scoria-info format tests

@pytest.mark.skipif(not SCORIA_INFO.exists(), reason="build/scoria-info not built")
def test_scoria_info_reads_synthetic_pack(tmp_path):
    p = tmp_path / "mini.scoria"
    tensors = [
        {"name": "embed_tokens.weight", "enc": "bf16", "shape": [4, 16], "res": "host",
         "parts": {"data": b"\x00" * (4 * 16 * 2)}},
        {"name": "layers.0.self_attn.q_proj.weight", "enc": "i8g64", "shape": [8, 64], "res": "gpu",
         "parts": {"codes": b"\x01" * (8 * 64), "scales": b"\x00\x3c" * 8}},
        {"name": "layers.0.mlp.experts.gate_up_proj", "enc": "q5g64", "shape": [2, 16, 64], "res": "gpu",
         "parts": {"codes": b"\x88" * (2 * 16 * 32), "hbits": b"\x00" * (2 * 16 * 8), "scales": b"\x00\x3c" * (2 * 16)}},
    ]
    _write_minimal_pack(p, tensors)
    r = subprocess.run([str(SCORIA_INFO), str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "embed_tokens.weight" in r.stdout or "3" in r.stdout


@pytest.mark.skipif(not SCORIA_INFO.exists(), reason="build/scoria-info not built")
def test_scoria_info_rejects_bad_magic(tmp_path):
    p = tmp_path / "bad.scoria"
    _write_minimal_pack(p, [], magic=b"BADMAGIC")
    r = subprocess.run([str(SCORIA_INFO), str(p)], capture_output=True, text=True)
    assert r.returncode != 0


@pytest.mark.skipif(not SCORIA_INFO.exists(), reason="build/scoria-info not built")
def test_scoria_info_rejects_truncated_file(tmp_path):
    p = tmp_path / "trunc.scoria"
    p.write_bytes(b"SCORIA\x00\x01\x10\x00")
    r = subprocess.run([str(SCORIA_INFO), str(p)], capture_output=True, text=True)
    assert r.returncode != 0


def test_pack_alignment_invariants(tmp_path):
    p = tmp_path / "align.scoria"
    tensors = [
        {"name": "t0", "enc": "bytes", "shape": [7], "res": "host", "parts": {"data": b"abcdefg"}},
        {"name": "t1", "enc": "f32", "shape": [3], "res": "gpu", "parts": {"data": struct.pack("<3f", 1.0, 2.0, 3.0)}},
    ]
    data_start, total = _write_minimal_pack(p, tensors)
    assert data_start % DATA_ALIGN == 0
    raw = p.read_bytes()
    assert len(raw) == total
    magic, hlen, ds = PREFIX.unpack_from(raw, 0)
    assert magic == MAGIC and ds == data_start
    hdr = json.loads(raw[PREFIX.size:PREFIX.size + hlen])
    for t in hdr["tensors"]:
        for off, sz in t["parts"].values():
            assert off % ALIGN == 0
            assert ds + off + sz <= len(raw)
    t1_off, t1_sz = hdr["tensors"][1]["parts"]["data"]
    assert struct.unpack_from("<3f", raw, ds + t1_off) == (1.0, 2.0, 3.0)


# ---------------------------------------------------------------- scoria_pack.py quantizer tests (when torch/numpy available)

def _import_sp():
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    conv_dir = str(ROOT / "convert")
    if conv_dir not in sys.path:
        sys.path.insert(0, conv_dir)
    import scoria_pack as SP
    return SP


def test_part_sizes_all_encodings():
    SP = _import_sp()
    assert SP.part_sizes("bf16", [4, 8]) == {"data": 64}
    assert SP.part_sizes("f32", [4, 8]) == {"data": 128}
    assert SP.part_sizes("i64", [5]) == {"data": 40}
    assert SP.part_sizes("i8row", [10, 64]) == {"codes": 640, "scales": 40}
    assert SP.part_sizes("i8row_t", [10, 64]) == {"codes": 64 * 16, "scales": 16 * 4}
    assert SP.part_sizes("i8g64", [8, 128]) == {"codes": 1024, "scales": 8 * 2 * 2}
    assert SP.part_sizes("i8g64_t", [10, 128]) == {"codes": 128 * 16, "scales": 2 * 16 * 2}
    assert SP.part_sizes("q4g32", [2, 8, 64]) == {"codes": 512, "scales": 64}
    assert SP.part_sizes("q5g64", [2, 8, 64]) == {"codes": 512, "hbits": 128, "scales": 32}
    assert SP.part_sizes("q6g32", [2, 8, 64]) == {"codes": 512, "hbits": 256, "scales": 64}
    assert SP.part_sizes("q6g32", [248320, 2048]) == {
        "codes": 248320 * 1024,
        "hbits": 248320 * 512,
        "scales": 248320 * 128,
    }
    assert SP.part_sizes("q4k", [2, 4, 256]) == {"codes": 1024, "hdr": 128}
    assert SP.part_sizes("q5k", [2, 4, 256]) == {"codes": 1024, "hdr": 128, "hbits": 256}
    assert SP.part_sizes("q6k", [2, 4, 256]) == {"codes": 1024, "hdr": 128, "hbits": 512, "d": 16}
    assert SP.part_sizes("q8_0", [4, 64]) == {"data": 4 * 2 * 34}
    with pytest.raises(ValueError):
        SP.part_sizes("unknown_enc", [4, 4])


@pytest.mark.parametrize("enc,shape,tol", [
    ("i8row", (16, 64), 0.02),
    ("i8row_t", (10, 64), 0.02),
    ("i8g64", (16, 128), 0.02),
    ("i8g64_t", (10, 128), 0.02),
    ("q4g32", (2, 8, 64), 0.15),
    ("q5g64", (2, 8, 128), 0.08),
    ("q6g32", (16, 128), 0.04),
    ("q6g32", (2, 8, 64), 0.04),
    ("q8_0", (8, 64), 0.02),
])
def test_encode_decode_roundtrip(enc, shape, tol):
    SP = _import_sp()
    import torch
    torch.manual_seed(0)
    w = torch.randn(shape, dtype=torch.float32)
    parts = SP.encode(w, enc)
    expected = SP.part_sizes(enc, shape)
    assert set(parts.keys()) == set(expected.keys())
    for k, sz in expected.items():
        assert parts[k].numel() * parts[k].element_size() == sz
    dec = SP.decode(parts, enc, shape)
    assert tuple(dec.shape) == shape
    rel = float((w - dec).pow(2).mean().sqrt() / w.pow(2).mean().sqrt())
    assert rel < tol, f"{enc}: rel_err={rel:.4f} >= {tol}"


@pytest.mark.parametrize("enc,fn_name,shape,tol", [
    ("q5g64", "enc_q5g64_gptq", (16, 128), 0.10),
    ("q4g32", "enc_q4g32_gptq", (16, 128), 0.18),
    ("q5g64", "enc_q5g64_gptq", (2, 8, 128), 0.10),
    ("q4g32", "enc_q4g32_gptq", (2, 8, 64), 0.18),
])
def test_gptq_roundtrip_layout_and_dtypes(enc, fn_name, shape, tol):
    SP = _import_sp()
    import torch
    torch.manual_seed(7)
    w = torch.randn(shape, dtype=torch.float32)
    k = shape[-1]
    x = torch.randn(256, k, dtype=torch.float32)
    H = x.T @ x
    enc_fn = getattr(SP, fn_name)
    parts = enc_fn(w, H, blocksize=128, damp=0.01)
    expected = SP.part_sizes(enc, shape)
    assert set(parts.keys()) == set(expected.keys())
    assert parts["codes"].dtype == torch.uint8
    assert parts["scales"].dtype == torch.float16
    if enc == "q5g64":
        assert parts["hbits"].dtype == torch.uint8
    for pname, sz in expected.items():
        assert parts[pname].is_contiguous()
        assert parts[pname].numel() * parts[pname].element_size() == sz
    dec = SP.decode(parts, enc, shape)
    assert tuple(dec.shape) == shape
    assert torch.isfinite(dec).all()
    rel = float((w - dec).pow(2).mean().sqrt() / w.pow(2).mean().sqrt())
    assert rel < tol, f"{fn_name}: rel_err={rel:.4f} >= {tol}"


@pytest.mark.parametrize("enc,rtn_name,gptq_name", [
    ("q5g64", "enc_q5g64", "enc_q5g64_gptq"),
    ("q4g32", "enc_q4g32", "enc_q4g32_gptq"),
])
def test_gptq_beats_rtn_on_correlated_activations(enc, rtn_name, gptq_name):
    SP = _import_sp()
    import torch
    torch.manual_seed(42)
    N, K, T = 32, 128, 512
    W = torch.randn(N, K, dtype=torch.float32)
    Z = torch.randn(T, 16, dtype=torch.float32)
    A = torch.randn(16, K, dtype=torch.float32)
    X = Z @ A + 0.1 * torch.randn(T, K, dtype=torch.float32)
    H = X.T @ X

    p_rtn = getattr(SP, rtn_name)(W)
    p_gptq = getattr(SP, gptq_name)(W, H, blocksize=128, damp=0.01)

    W_rtn = SP.decode(p_rtn, enc, W.shape)
    W_gptq = SP.decode(p_gptq, enc, W.shape)

    err_rtn = float(((W - W_rtn) @ X.T).norm())
    err_gptq = float(((W - W_gptq) @ X.T).norm())
    assert err_gptq < err_rtn, f"{gptq_name}: GPTQ err {err_gptq:.4f} not < RTN err {err_rtn:.4f}"


@pytest.mark.parametrize("enc,rtn_name,gptq_name", [
    ("q5g64", "enc_q5g64", "enc_q5g64_gptq"),
    ("q4g32", "enc_q4g32", "enc_q4g32_gptq"),
])
def test_gptq_fallback_to_rtn_on_bad_hessian(enc, rtn_name, gptq_name):
    SP = _import_sp()
    import torch
    torch.manual_seed(123)
    W = torch.randn(8, 64, dtype=torch.float32)
    H_bad = torch.full((64, 64), float("nan"), dtype=torch.float32)
    p_rtn = getattr(SP, rtn_name)(W)
    p_fb = getattr(SP, gptq_name)(W, H_bad)
    assert set(p_fb.keys()) == set(p_rtn.keys())
    for k in p_rtn:
        assert torch.equal(p_fb[k], p_rtn[k])


def test_q6g32_layout_size_and_accuracy():
    SP = _import_sp()
    import torch
    torch.manual_seed(2026)
    rows, k = 32, 256
    w = torch.randn(rows, k, dtype=torch.float32)
    w[0, :32] = 0.0  # all-zero group edge case
    parts = SP.enc_q6g32(w)
    expected = SP.part_sizes("q6g32", [rows, k])
    assert set(parts.keys()) == {"codes", "hbits", "scales"}
    assert parts["codes"].dtype == torch.uint8 and parts["codes"].is_contiguous()
    assert parts["hbits"].dtype == torch.uint8 and parts["hbits"].is_contiguous()
    assert parts["scales"].dtype == torch.float16 and parts["scales"].is_contiguous()
    for pname, sz in expected.items():
        assert parts[pname].numel() * parts[pname].element_size() == sz
    # Total = 6.5 bpw
    total_bytes = sum(expected.values())
    assert total_bytes * 8 == rows * k * 6.5

    # Verify bit-exact unpacking layout against manual element-by-element extraction
    c = parts["codes"].reshape(rows, k // 2)
    hb = parts["hbits"].reshape(rows, k // 4)
    sc = parts["scales"].reshape(rows, k // 32).float()
    manual = torch.empty((rows, k), dtype=torch.float32)
    for j in range(k):
        cb = c[:, j >> 1]
        lo = (cb >> 4) if (j & 1) else (cb & 15)
        hi = (hb[:, j >> 2] >> (2 * (j & 3))) & 3
        u = (lo | (hi << 4)).to(torch.int32)
        assert int(u.min()) >= 1 and int(u.max()) <= 63
        manual[:, j] = (u.float() - 32.0) * sc[:, j >> 5]
    dec = SP.dec_q6g32(parts, (rows, k))
    assert torch.equal(dec, manual)
    assert torch.all(dec[0, :32] == 0.0)
    assert torch.isfinite(dec).all()

    # Accuracy: strictly better than q5g64 and < 3% rel RMS error on normal weights
    rel_q6 = float((w - dec).pow(2).mean().sqrt() / w.pow(2).mean().sqrt())
    rel_q5 = float((w - SP.dec_q5g64(SP.enc_q5g64(w), (rows, k))).pow(2).mean().sqrt() / w.pow(2).mean().sqrt())
    assert rel_q6 < 0.03, f"q6g32 rel_err={rel_q6:.4f} >= 0.03"
    assert rel_q6 < rel_q5, f"q6g32 rel_err={rel_q6:.4f} not < q5g64 rel_err={rel_q5:.4f}"


def _convert_mod():
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    for d in (str(ROOT / "convert"),):
        if d not in sys.path:
            sys.path.insert(0, d)
    import convert
    return convert


IQ5_RECIPE = "gate=IQ5_KSw+Q4_K@mtp,up=IQ5_KSw+Q4_K@mtp,down=IQ5_Kw@0-19+IQ5_KSw@20-39+Q4_K@mtp"


@pytest.mark.parametrize("spec,imatrix,gptq,err", [
    (IQ5_RECIPE, "im.pt", None, None),
    (IQ5_RECIPE, None, None, "needs --imatrix"),
    ("gate=Q5_K,up=Q5_K,down=Q6_K@5+Q5_K", None, None, None),             # single layer + fallback entry
    ("gate=Q5_K,up=Q5_K,down=Q5_K@0-19+Q6_K@10-39", None, None, "covered by both"),
    ("gate=Q5_K,up=Q5_K,down=Q5_K@19-0", None, None, "range must satisfy"),
    ("gate=Q5_K,up=Q5_K,down=Q5_K@0-40", None, None, "range must satisfy"),
    ("gate=Q5_K,up=Q5_K,down=Q5_K@0-19", None, None, "not covered"),
    ("gate=Q5_K,up=Q5_K,down=Q4_Kg@mtp+Q5_K", None, "g", "no calibration data"),
    ("gate=Q3_K,up=Q5_K,down=Q5_K", None, None, "bad expert recipe entry"),
    ("gate=IQ5_KS,up=IQ5_K,down=Q5_K", None, None, "no engine kernel"),
    ("gate=Q5_K,up=Q5_K", None, None, "exactly gate="),
    ("gate=Q5_Kg,up=Q5_K,down=Q5_K", None, None, "needs --gptq-dir"),
])
def test_kq_check(spec, imatrix, gptq, err):
    import types
    C = _convert_mod()
    a = types.SimpleNamespace(n_layers=40, imatrix=imatrix, gptq_dir=gptq,
                              experts_kq=dict(kv.split("=") for kv in spec.split(",")))
    got = C.kq_check(a)
    assert (got is None) if err is None else (got is not None and err in got), got


def test_kq_recipe_fallback_is_order_independent():
    C = _convert_mod()
    for spec in ("Q6_K@5+Q5_K", "Q5_K+Q6_K@5"):
        assert C.kq_recipe(spec, 5) == "Q6_K" and C.kq_recipe(spec, 6) == "Q5_K"
    assert C.kq_recipe("IQ5_KSw+Q4_K@mtp", None) == "Q4_K"
