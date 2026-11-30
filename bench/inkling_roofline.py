"""Roofline for Inkling-2-Mini on base M5 at checkpoint precision: per op inside a layer, per layer.

Inputs: the two measured roofs (results/microbench_summary.md: 15.5 TFLOP/s dense bf16 matmul,
128 GB/s DRAM read), checkpoint tensor sizes, and input shapes. Nothing is timed.

Each op is one kernel. compute = FLOPs / 15.5e12, memory = bytes / 128e9, floor = max of the two.
Bytes = weights read once per pass + activations read and written at MLX's dtypes
(bf16 matmul inputs/outputs, fp32 residual stream and norm outputs).
Assumed fusions: SwiGLU in the gate_up epilogue, weighted combine in the down kernel.

Regimes (one forward of S new tokens after d cached):
  prefill  S=2048, d=0
  midfill  S=2048, d=18432 (90% prefix reuse, as in AgentX turns of ~20K)
  decode   DSpark speculative decoding at d=20480: one target verify forward of S = K+1 tokens
           plus one draft round; tok/s = AL / (verify + draft). Plain decode (S=1) for reference.
Ops are grouped into rows; each row is treated as one kernel: floor = max(compute, memory).

    python3 bench/inkling_roofline.py
"""

import json
import math
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "data/inkling/hf/model-00001-of-00001.safetensors"
PEAK, BW = 15.5e12, 128e9

D, H, HKV, HD, QD, KVD = 2304, 24, 8, 128, 3072, 1024
DREL, REL, WIN, NE, TOPK, FF, VOCAB, RANK = 16, 1024, 1024, 128, 8, 1152, 201024, 64
KV_TOK = 2 * KVD * 2                       # bf16 K + V per token per pass = 4096 B
GLOBAL = {5, 11, 17, 23}
CORE = range(6, 18)
# distinct experts touched per pass for S consecutive tokens (real routing traces, routing_{code,docs}.npz)
EXPERTS_TOUCHED = {1: 8.0, 2: 12.8, 4: 20.0, 8: 30.5, 2048: 119.0}
CTX = 20480
REGIMES = {"prefill": (2048, 0), "midfill": (2048, 18432)}

# DSpark drafter (mtp.safetensors header): 3 dense layers (0, 2 sliding window; 1 global), block of 8
DRAFT_LAYER_ATTN = 14.16e6 * 2 + 4.72e6 * 2      # q, o, k, v (bf16 bytes)
DRAFT_LAYER_CTX = 4.72e6 * 2                     # k_proj_ctx, v_proj_ctx on target features
DRAFT_LAYER_MLP = 42.47e6 * 3                    # gate, up, down 2304x9216
MARKOV_W2 = 201024 * 256 * 2                     # unembed @ hidden_out, read every sequential draft step
MARKOV_RNN = 768 * 5120 * 2                      # rnn_proj
# acceptance length (tokens per target forward, incl. the bonus token), bundled drafter, K = 7
AL_K7 = {"GSM8K, temp 0 (vLLM PR #69028)": 3.55, "SPEED-Bench (DGX Spark report)": 3.0}


def header():
    f = open(CKPT, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    size = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}
    return {k: math.prod(v["shape"]) * size[v["dtype"]] for k, v in h.items()}


HDR = header()


def wbytes(l, *parts):
    pre = f"model.llm.layers.{l}."
    return sum(b for k, b in HDR.items() if k.startswith(pre) and any(k[len(pre):].startswith(p) for p in parts))


def blocks_at(l):
    # block states seen by the attention input and the MLP input of layer l (each pass restarts
    # from the prelude's states; a block boundary, l % 6 == 0, appends one)
    nb = l // 6 + (1 if l % 6 else 0)
    return nb, nb + (l % 6 == 0)


def ops(l, p, S, d):
    """[(name, FLOPs, bytes)] for one pass of layer l. p = loop pass (1 outside the core)."""
    glob, msgs = l in GLOBAL, (l in CORE and p > 1)
    n_in = 3 if (glob or msgs) else 1          # distinct q/k/v input streams
    nb, na = blocks_at(l)
    nq = 3 if glob else 1
    n_e = EXPERTS_TOUCHED[S]
    if glob:
        pairs, keys = S * d + S * (S + 1) // 2, d + S
    else:
        pairs, keys = sum(min(WIN, d + i + 1) for i in range(S)), min(d, WIN - 1) + S
    w_proj = wbytes(l, "attn.wq_du", "attn.wk_dv", "attn.wv_dv", "attn.wr_du", "attn.gate_attn", "attn.attn_sink")
    w_conv = wbytes(l, "attn.k_sconv", "attn.v_sconv")
    w_dyn = wbytes(l, "attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj")
    w_gu = wbytes(l, "mlp.experts.w13") / NE
    w_dn = wbytes(l, "mlp.experts.w2") / NE
    r = []
    r.append(("qkvrg_proj", 2 * w_proj / 2 * S, w_proj + S * (n_in * D * 2 + (2 * QD + 2 * KVD + H * DREL + H) * 2)))
    r.append(("clips", 5 * (QD + 2 * KVD + H * DREL) * S, S * (QD + 2 * KVD + H * DREL) * 2 * 2))
    r.append(("kv_conv", (2 * 4 * 2 * KVD + 2 * w_dyn / 2) * S,
              w_conv + S * (2 * KVD * 2 * 2 + (2 * D * 2 if glob else 0))))
    r.append(("rel_bias", 2 * DREL * REL * H * S, DREL * REL * 2 + S * (H * DREL * 2 + H * REL * 2)))
    r.append(("attn_core", 4 * H * HD * pairs, keys * KV_TOK + S * KV_TOK + S * (2 * QD * 2 + H * REL * 2 + H * 2)))
    r.append(("gate_mul", 2 * QD * S, S * 3 * QD * 2))
    r.append(("o_proj", 2 * QD * D * S, wbytes(l, "attn.wo_ud") + S * (QD * 2 + D * 2)))
    r.append(("post_attn_conv", 2 * 4 * D * S, wbytes(l, "attn_sconv") + S * 2 * D * 2))
    glue = (D * 2 + D * 4) + n_in * (D * 4 + D * 2) + (D * 2 + 2 * D * 4) + 2 * D * 4 + (D * 4 + D * 2) \
        + (D * 4 + D * 2 + D * 2)
    r.append(("norms_residual", 10 * D * S, S * glue))
    dep_b = (na + 1) * D * 4 + D * 4 + ((nb + 1) * D * 4 + nq * D * 4 if l > 0 else 0)
    dep_f = 4 * (na + 1) * D + (4 * (nb + 1) * D * nq if l > 0 else 0)
    r.append(("depth_attn", dep_f * S, dep_b * S))
    if msgs:
        r.append(("msg_input", 4 * 2 * 4 * D * S, S * (2 * D * 4 + 4 * D * 4)))
        r.append(("msg_gates", 4 * 2 * (RANK * 2 * D + 2 * D * RANK) * S,
                  wbytes(l, "controllers") + S * 4 * (2 * D * 4 + 2 * D * 4 + D * 4)))
    r.append(("router", 2 * NE * D * S, wbytes(l, "mlp.gate") + S * (D * 2 + TOPK * 8)))
    r.append(("experts_gate_up", 2 * TOPK * D * 2 * FF * S, n_e * w_gu + S * (D * 2 + TOPK * FF * 2)))
    r.append(("experts_down", 2 * TOPK * FF * D * S, n_e * w_dn + S * (TOPK * FF * 2 + D * 4)))
    r.append(("post_mlp_conv", 2 * 4 * D * S, wbytes(l, "mlp_sconv") + S * 2 * D * 2))
    return r


FORMULA = {  # per pass; S new tokens, n_in input streams, n_e distinct experts, k keys in range, P pairs
    "qkvrg_proj": ("Q, K, V, R, output-gate, sink projections (one matmul)", "2 x 19.81M x S",
                   "39.6 MB + S x (n_in x 4608 + 17200)"),
    "clips": ("Q/K/R L2 clips, V RMS norm", "5 x 5504 x S", "S x 22016"),
    "kv_conv": ("K and V short convs (global: + dynamic conv weights)", "16384 x S (+ 295K x S)",
                "S x 8192 (+ 295 KB + S x 9216)"),
    "rel_bias": ("Relative-bias table R @ P (24 heads x 1024 distances)", "786K x S", "32 KB + S x 49920"),
    "attn_core": ("Attention core: QK, softmax, PV", "12288 x P", "k x 4096 + S x 4096 + S x 61488"),
    "gate_mul": ("Output gate: sigmoid(g) x attn", "6144 x S", "S x 18432"),
    "o_proj": ("Output projection", "2 x 7.08M x S", "14.2 MB + S x 10752"),
    "post_attn_conv": ("Post-attention short conv", "18432 x S", "S x 9216"),
    "norms_residual": ("Norms, residual adds", "~23K x S", "S x (87552 + n_in x 13824)"),
    "depth_attn": ("Depth attention: attention input + MLP input", "small", "S x (blocks+1) x 9216 x 2 + outputs"),
    "msg_input": ("Message input (depth attention over the previous pass)", "small", "S x 55296"),
    "msg_gates": ("4 message gates (rank 64)", "2 x 2.36M x S", "4.7 MB + S x 184320"),
    "router": ("Router", "2 x 295K x S", "0.59 MB + S x 4672"),
    "experts_gate_up": ("Experts gate_up + SwiGLU", "2 x 8 x 2304 x 2304 x S = 84.9M x S",
                        "n_e x 2.99 MB (FP8: 5.47) + S x 23040"),
    "experts_down": ("Experts down + weighted combine", "2 x 8 x 1152 x 2304 x S = 42.5M x S",
                     "n_e x 1.49 MB (FP8: 2.74) + S x 27648"),
    "post_mlp_conv": ("Post-MLP short conv", "18432 x S", "S x 9216"),
}


GROUPS = [
    ("Attention projections (Q, K, V, R, gate, sink, output)", ["qkvrg_proj", "o_proj"]),
    ("Attention core (relative-bias table, QK/softmax/PV, KV read)", ["rel_bias", "attn_core"]),
    ("MoE (router, experts gate_up + down)", ["router", "experts_gate_up", "experts_down"]),
    ("Loop messages (message input + 4 gates; passes 2-3 only)", ["msg_input", "msg_gates"]),
    ("Small ops (norms, residuals, clips, convs, gate mul, depth attention)",
     ["clips", "kv_conv", "gate_mul", "post_attn_conv", "norms_residual", "depth_attn", "post_mlp_conv"]),
]


def visits():
    return [(l, 1) for l in range(6)] + [(l, p) for p in (1, 2, 3) for l in CORE] + [(l, 1) for l in range(18, 24)]


def unembed(S=1):
    return 2 * VOCAB * D * S, VOCAB * D * 2 + S * VOCAB * 4


def grouped(l, p, S, d):
    o = {name: (f, b) for name, f, b in ops(l, p, S, d)}
    out = []
    for gname, members in GROUPS:
        f = sum(o[m][0] for m in members if m in o)
        b = sum(o[m][1] for m in members if m in o)
        out.append((gname, f / PEAK, b / BW))
    return out


def forward_floor(S, d, logit_rows=1):
    tot = 0.0
    for l, p in visits():
        tot += sum(max(c, m) for _, c, m in grouped(l, p, S, d))
    f, b = unembed(logit_rows)
    return tot + max(f / PEAK, b / BW)


def draft(K, d):
    """One DSpark draft round: backbone over the block (K+1 positions), lm head, K Markov steps."""
    B = K + 1
    w_bb = 3 * (DRAFT_LAYER_ATTN + DRAFT_LAYER_CTX + DRAFT_LAYER_MLP)
    f_bb = 2 * (w_bb / 2) * B
    kv = (2 * (min(d, WIN) + B) + (d + B)) * KV_TOK          # layers 0, 2 windowed; layer 1 global
    f_att = 4 * H * HD * B * (2 * min(d + B, WIN) + d + B)
    rows = [("Backbone, 3 dense layers (attention + MLP weights)", f_bb / PEAK, (w_bb + B * 30 * D * 2) / BW),
            ("Draft attention (KV read)", f_att / PEAK, kv / BW),
            ("LM head over the block (target unembedding)", 2 * VOCAB * D * B / PEAK, (VOCAB * D * 2 + B * VOCAB * 4) / BW),
            (f"Markov head, {K} sequential steps (unembed @ hidden_out each)", K * 2 * (MARKOV_W2 + MARKOV_RNN) / 2 / PEAK,
             K * (MARKOV_W2 + MARKOV_RNN + VOCAB * 4) / BW)]
    return rows


def al_geometric(al_k7, K):
    # constant per-position acceptance p with p + ... + p^7 = AL7 - 1, then AL_K = 1 + p + ... + p^K
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        lo, hi = (p, hi) if sum(p ** i for i in range(1, 8)) < al_k7 - 1 else (lo, p)
    return 1 + sum(p ** i for i in range(1, K + 1))


def t(x):
    return f"{x * 1e3:.2f}"


def layer_table(P, S, d, unit="ms"):
    lay = {"Sliding window (layer 8)": (8, 2), "Global (layer 11)": (11, 2)}
    res = {k: grouped(l, p, S, d) for k, (l, p) in lay.items()}
    P(f"| Op group (one pass, loop pass 2-3) | SW compute | SW memory | **SW floor** | Global compute | Global memory | **Global floor** |")
    P("|---|---|---|---|---|---|---|")
    tot = {k: [0.0, 0.0, 0.0] for k in lay}
    for i, (gname, _) in enumerate(GROUPS):
        cells = []
        for k in lay:
            _, c, m = res[k][i]
            tot[k][0] += c; tot[k][1] += m; tot[k][2] += max(c, m)
            cells.append(f"{t(c)} | {t(m)} | **{t(max(c, m))}**")
        P(f"| {gname} | " + " | ".join(cells) + " |")
    P("| **Layer pass total** | " + " | ".join(f"{t(v[0])} | {t(v[1])} | **{t(v[2])}**" for v in tot.values()) + " |")


def main():
    L = []
    P = L.append
    P("All times in ms. compute = FLOPs / 15.5 TFLOP/s, memory = bytes / 128 GB/s, floor = max of the two; "
      "each row is treated as one kernel.\n")
    for name, (S, d) in REGIMES.items():
        P(f"### {name.capitalize()}: {S} new tokens, {d} cached\n")
        layer_table(P, S, d)
        P(f"\nWhole forward (48 passes + one logits row): **{t(forward_floor(S, d))} ms** "
          f"({S / forward_floor(S, d):.0f} tok/s).\n")
    plain = forward_floor(1, CTX)
    for K in (7,):
        S = K + 1
        P(f"### Decode with DSpark: verify {S} tokens (K = {K} drafts), {CTX} cached\n")
        layer_table(P, S, CTX)
        ver = forward_floor(S, CTX, S)
        P(f"\nVerify forward (48 passes + {S} logits rows): **{t(ver)} ms**. "
          f"Experts touched per pass: {EXPERTS_TOUCHED[S]:.1f} for {S} tokens vs 8 for one.\n")
        P(f"Draft round (block of {S}):\n")
        P("| Draft op | Compute | Memory | **Floor** |")
        P("|---|---|---|---|")
        dr = 0.0
        for gname, c, m in draft(K, CTX):
            dr += max(c, m)
            P(f"| {gname} | {t(c)} | {t(m)} | **{t(max(c, m))}** |")
        P(f"| **Draft total** | | | **{t(dr)}** |\n")
    P("### Decode throughput\n")
    P("| Mode | Verify | Draft | Round | AL | tok/s |")
    P("|---|---|---|---|---|---|")
    P(f"| Plain decode | {t(plain)} | – | {t(plain)} | 1 | **{1 / plain:.1f}** |")
    for K in (7, 3):
        ver = forward_floor(K + 1, CTX, K + 1)
        dr = sum(max(c, m) for _, c, m in draft(K, CTX))
        for src, al7 in AL_K7.items():
            al = al7 if K == 7 else al_geometric(al7, K)
            tag = src if K == 7 else f"{src}, geometric estimate"
            P(f"| DSpark K={K} ({tag}) | {t(ver)} | {t(dr)} | {t(ver + dr)} | {al:.2f} | **{al / (ver + dr):.1f}** |")
        P(f"| DSpark K={K}: break-even AL | | | | {(ver + dr) / plain:.2f} | {1 / plain:.1f} |")
    out = "\n".join(L)
    print(out)
    (ROOT / "results/inkling_roofline_tables.md").write_text(out + "\n")


if __name__ == "__main__":
    main()
