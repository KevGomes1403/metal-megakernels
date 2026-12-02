"""Microbenchmark: the megakernel MoE ops (kernels/megakernel/model.py mk_moe_up / mk_moe_down_a) alone,
on the real NVFP4 expert weights of all 44 NVFP4 layer visits, with synthetic routing of L tokens
(token 0: 8 random experts; later tokens reuse an earlier token's expert with probability --share).

Reports in-kernel GB/s (expert bytes / time) per op for L = 1 (decode) and L = 4 (verify).
A quick loop for kernel variants: the program has only plan + moe ops, so it compiles fast.

    third_party/mlx-lm-inkling/.venv/bin/python -m bench.mk_moe_micro [--L 1,4] [--share 0.5]
"""

import argparse
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from kernels.megakernel import model as M
from kernels.megakernel.mk import Program, Ptrs, f2u, megakernel

from .inkling_prefill_profile import MODEL


def routing(L, share, rng):
    out = []
    for t in range(L):
        prev = sorted({e for r in out for e in r})
        row = []
        while len(row) < 8:
            e = int(rng.choice(prev)) if prev and rng.random() < share else int(rng.integers(128))
            if e not in row:
                row.append(e)
        out.append(row)
    return np.array(out, np.uint32).reshape(-1)


def cpu_slot_plan(idx):
    """One unit per (token, k) slot, sorted by expert (shared experts' rows stream concurrently): cnt = 1."""
    out = np.zeros(129 + 64 * 8, np.uint32)
    order = np.argsort(idx, kind="stable")
    out[0] = len(idx)
    for u, s_ in enumerate(order):
        out[1 + u] = idx[s_]
        out[65 + u] = 1
        out[129 + u * 8] = s_
    return mx.array(out)


def cpu_moe_plan(idx):
    """kernels/megakernel/model.mk_moe_plan_sg on the CPU."""
    out = np.zeros(129 + 64 * 8, np.uint32)
    ue = []
    for s_, e in enumerate(idx.tolist()):
        if e not in ue:
            ue.append(e)
        u = ue.index(e)
        out[129 + u * 8 + out[65 + u]] = s_
        out[65 + u] += 1
    out[0] = len(ue)
    out[1:1 + len(ue)] = ue
    return mx.array(out)


def build(model, L, share, iters, seed=0, nobar=False, cpu_plan=False, skip=(), perslot=False, max_layers=None, var=(32, 4, 4), mx8only=False):
    lm = model.model.language_model
    rng = np.random.default_rng(seed)
    P, ops = Ptrs(), M.Ops()
    prog = Program()
    z = lambda *s, dt=mx.float32: mx.zeros(s, dt)
    h2 = (mx.random.normal((M.LMAX, M.D)) * 0.5).astype(mx.bfloat16)
    act, ys = z(M.LMAX * 8, 1152, dt=mx.bfloat16), z(M.LMAX * 8, M.D)
    plan = z(129 + 64 * 8, dt=mx.uint32)
    stats = z(64, dt=mx.uint32)
    idxs, nus, nbytes = [], [], 0
    maxc = 1 if perslot else min(L, 4)
    for vi, li in enumerate(list(range(6)) + [l for _ in range(3) for l in range(6, 18)] + list(range(18, 24))):
        ex = lm.layers[li].mlp.experts
        gu, dn = ex.gate_up_proj, ex.down_proj
        if (gu.mode == "mxfp8") != mx8only:
            continue
        if max_layers is not None and len(nus) >= max_layers:
            break
        idx = mx.array(routing(L, share, rng))
        idxs.append(idx)
        nu = len(set(np.array(idx).tolist()))
        nus.append(nu)
        nbytes += nu * 2304 * (2304 + 72 + 1152 + 36) if mx8only else nu * 2304 * (1152 + 144) + nu * 2304 * (576 + 72)
        if cpu_plan:     # plan precomputed on the CPU (no plan op in the kernel)
            plan = (cpu_slot_plan if perslot else cpu_moe_plan)(np.array(idx))
        else:
            ops.add("plan", None, "if (tg == 0 && sgi == 0) mk_moe_plan_sg(" + M._pp("const uint", 0) + ", p[2], " + M._pp("uint", 1) + ", lane);")
            prog.raw(ops.ids["plan"], 0, 0, [P(idx), P(plan), 8 * L])
        if "up" in skip:
            continue
        sg, ru, rd = var    # simdgroups per threadgroup used, rows per step (up, down)
        sgw = (lambda c: c) if sg == 32 else (lambda c: "if (sgi < TPG / 64) " + c.replace("gsg, nsg, lane)", M.HALF_SG + ", lane)"))
        ops.add("moe_up", None, sgw(f"mk_moe_up<{maxc}, {ru}>(p[8] != 0, " + M.MUP_ARGS + ";"))
        prog.raw(ops.ids["moe_up"], 2304, M.D, [P(gu.weight), P(gu.scales), P(gu.global_scale if not mx8only else plan), P(plan), P(h2), P(act),
                                                f2u(ex.act_fn.gate_softcap), f2u(ex.act_fn.up_softcap), int(mx8only), L], nobar)
        dargs = ", ".join([M._pp("const uint8_t", 0), M._pp("const uint8_t", 1), M._pp("const float", 2), M._pp("const uint", 3),
                           M._pp("const bfloat16_t", 4), M._pp("float", 5)]) + ", n, k, gsg, nsg, lane)"
        if "down" in skip:
            continue
        ops.add("moe_down_a", None, sgw(f"mk_moe_down_a<{maxc}, {rd}>(p[6] != 0, {dargs};"))
        prog.raw(ops.ids["moe_down_a"], M.D, 1152, [P(dn.weight), P(dn.scales), P(dn.global_scale if not mx8only else plan), P(plan), P(act), P(ys), int(mx8only), L],
                 nobar)
    loop = prog.raw(15, 0, 0, [iters, 0])
    ext = ops.ext(f"moe_micro_{L}_{maxc}_{len(ops.ids)}_{var[0]}_{var[1]}_{var[2]}")
    return prog, loop, ext, P, nbytes, nus, ops


def classes_alone(model, L, share, iters, nobar=False, cpu_plan=False, skip=(), perslot=False, var=(32, 4, 4), mx8only=False):
    prog, loop, ext, P, nbytes, nus, ops = build(model, L, share, iters, nobar=nobar, cpu_plan=cpu_plan, skip=skip, perslot=perslot,
                                                 var=var, mx8only=mx8only)
    table = P.table()
    base = np.array(prog.array()).reshape(-1, 32)
    names = {i: k for k, i in ops.ids.items()}

    def t(arr):
        a = mx.array(arr.reshape(-1))
        best = 1e9
        for _ in range(3):
            mx.synchronize()
            t0 = time.perf_counter()
            out = megakernel(a, table, M.G, M.TPG, ext=ext, tgmem=M.TGMEM)
            mx.eval(out)
            best = min(best, time.perf_counter() - t0)
            assert out[1].item() == 0
        return best / iters * 1e3

    t(base)   # compile
    full = t(base)
    res = {"full": full}
    pp = base.copy()
    for i in range(len(pp) - 2):
        if names.get(pp[i, 0]) != "plan":
            pp[i, 0] = 127
    res["plan"] = t(pp)
    for keep in [k_ for k_ in ("moe_up", "moe_down_a") if k_ in ops.ids]:
        p = base.copy()
        for i in range(len(p) - 2):
            if names.get(p[i, 0]) not in (keep, "plan"):
                p[i, 0] = 127
        res[keep] = t(p)
    res.setdefault("moe_up", 1e-9)
    res.setdefault("moe_down_a", 1e-9)
    up_b = sum(nu * 2304 * ((2304 + 72) if mx8only else (1152 + 144)) for nu in nus)
    dn_b = sum(nu * 2304 * ((1152 + 36) if mx8only else (576 + 72)) for nu in nus)
    print(f"L={L} share={share}{' NOBAR' if nobar else ''} SG={var[0]} RPS up/down={var[1]}/{var[2]}: {len(nus)} layers, unique experts mean {np.mean(nus):.1f}; "
          f"all {full:.2f} ms ({nbytes / full / 1e6:.0f} GB/s) | up {res['moe_up']:.2f} ms ({up_b / res['moe_up'] / 1e6:.0f} GB/s) "
          f"| down {res['moe_down_a']:.2f} ms ({dn_b / res['moe_down_a'] / 1e6:.0f} GB/s) | plan+barriers alone {res['plan']:.2f} ms", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="1,4")
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--nobar", action="store_true", help="timing only: no grid barrier after the moe ops")
    ap.add_argument("--cpu-plan", action="store_true", help="plans precomputed on the CPU: no plan op in the kernel")
    ap.add_argument("--skip", default="", help="comma list of ops not compiled in (up, down)")
    ap.add_argument("--perslot", action="store_true", help="one unit per slot, expert-sorted (with --cpu-plan)")
    ap.add_argument("--var", default="32,4,4", help="semicolon list sg,rps_up,rps_down")
    ap.add_argument("--mx8", action="store_true", help="only the MXFP8 layer visits")
    a = ap.parse_args()
    mx.set_wired_limit(24 << 30)
    model, _ = load(str(MODEL))
    for L in map(int, a.L.split(",")):
        for v in a.var.split(";"):
            classes_alone(model, L, a.share, a.iters, a.nobar, a.cpu_plan, tuple(a.skip.split(",")) if a.skip else (), a.perslot,
                          tuple(int(t) for t in v.split(",")), a.mx8)


if __name__ == "__main__":
    main()


def mlx_reference(model, L, share, iters=8, chain=True):
    """The fused path's small-L MoE (kernels/inkling/decode_moe.moe_small) on the same kind of routing."""
    from kernels.inkling import decode_moe as DM
    lm = model.model.language_model
    rng = np.random.default_rng(0)
    work, nbytes = [], 0
    for li in list(range(6)) + [l for _ in range(3) for l in range(6, 18)] + list(range(18, 24)):
        ex = lm.layers[li].mlp.experts
        if ex.gate_up_proj.mode == "mxfp8":
            continue
        idx = mx.array(routing(L, share, rng).reshape(L, 8))
        nu = len(set(np.array(idx).reshape(-1).tolist()))
        nbytes += nu * 2304 * (2304 + 72 + 1152 + 36) if mx8only else nu * 2304 * (1152 + 144) + nu * 2304 * (576 + 72)
        work.append((ex, idx))
    h2 = (mx.random.normal((L, M.D)) * 0.5).astype(mx.bfloat16)
    wts = mx.ones((L, 8)) / 8
    res = mx.zeros((L, M.D), mx.bfloat16)
    st = mx.zeros((3, M.D), mx.bfloat16)
    wc = mx.zeros((M.D, 4), mx.bfloat16)
    def run():
        outs = []
        x_ = h2
        for ex, idx in work:
            if L == 1:
                o = DM.moe_decode(x_, idx, wts, ex, res, st, wc, 30.0, 30.0)
            else:
                o = DM.moe_small(x_, idx, wts, ex, res, st, wc, 30.0, 30.0)
            outs.append(o[0])
            if chain:
                x_ = o[0]          # the next layer's MoE input is this layer's output (a real forward is sequential)
        mx.eval(outs)
    run()
    best = 1e9
    for _ in range(iters):
        mx.synchronize()
        t0 = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - t0)
    print(f"MLX fused L={L} share={share} chain={chain}: {best * 1e3:.2f} ms ({nbytes / best / 1e9:.0f} GB/s incl. launches)", flush=True)


if __name__ == "__main__" and False:
    pass
