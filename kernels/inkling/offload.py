"""SSD expert offload for Inkling: streamed layers keep their experts in a fixed RAM pool.

* Expert file: every (layer, expert) of the streamed formats as one contiguous record,
  16 KiB aligned, parts in MLX layout [gate_up weight | gate_up scales | down weight |
  down scales]. Written once by `repack`.
* Pool: per quantization format, S slots of each part (S x the per-expert shape) as MLX
  arrays. The CPU fills slots with preadv straight into the arrays' unified memory
  (NumPy views); the MoE kernels take slot ids in place of expert ids.
* Policy: LRU over the slots of a format. A streamed layer visit evaluates its routing
  (one GPU->CPU round trip), loads the misses with parallel reads, and runs the MoE on the
  pool. Lossless: the experts used are always the routed ones.

Safety: a slot is only overwritten during `ensure`, after mx.eval(idx). Every earlier MoE
kernel that read the pool feeds the hidden state that idx depends on, so it has finished.

    from kernels.inkling.offload import ExpertCache, repack
    repack(model, path)                        # once
    cache = ExpertCache(model, path, streamed=range(24), budget_gb=8)
    cache.install(model)                       # after kernels.inkling.prefill.patch(model)
"""

import collections
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import numpy as np

ALIGN = 16384
PREFILL_L = 64   # visits with more tokens load whole layers (prefill path)
F_NOCACHE = 48
PARTS = (("gate_up_proj", "weight"), ("gate_up_proj", "scales"), ("down_proj", "weight"), ("down_proj", "scales"))


def _layers(model):
    return model.model.language_model.layers


def _np(a):
    return np.array(a, copy=False)


def repack(model, path, layers=range(24)):
    """Write the expert records of `layers` to `path` (+ path.json metadata)."""
    path = Path(path)
    meta = {"layers": {}}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    import fcntl
    fcntl.fcntl(fd, F_NOCACHE, 1)
    off = 0
    for l in layers:
        ex = _layers(model)[l].mlp.experts
        parts = [getattr(getattr(ex, m), p) for m, p in PARTS]
        mx.eval(parts)
        nbytes = [a[0].nbytes for a in parts]
        rec = -(-sum(nbytes) // ALIGN) * ALIGN
        E = parts[0].shape[0]
        meta["layers"][str(l)] = {"mode": ex.gate_up_proj.mode, "base": off, "rec": rec, "E": E,
                                  "shapes": [list(a.shape[1:]) for a in parts],
                                  "dtypes": [str(a.dtype) for a in parts]}
        views = [_np(a).view(np.uint8).reshape(E, -1) for a in parts]
        buf = np.zeros((E, rec), np.uint8)
        o = 0
        for v, n in zip(views, nbytes):
            buf[:, o:o + n] = v
            o += n
        os.pwrite(fd, buf.data, off)
        off += E * rec
        del buf, views, parts
    os.close(fd)
    path.with_suffix(".json").write_text(json.dumps(meta))
    return meta


class _PoolLinear:
    """QuantizedSwitchLinear stand-in over pool arrays (indices are slot ids)."""

    def __init__(self, src, weight, scales, global_scale):
        self.weight, self.scales, self.global_scale = weight, scales, global_scale
        self.group_size, self.bits, self.mode = src.group_size, src.bits, src.mode

    def __call__(self, x, indices, sorted_indices=False):
        return mx.gather_qmm(x, self.weight, self.scales, None, rhs_indices=indices, transpose=True,
                             group_size=self.group_size, bits=self.bits, mode=self.mode,
                             global_scale=self.global_scale, sorted_indices=sorted_indices)


class _Experts:
    def __init__(self, gate_up_proj, down_proj, act_fn):
        self.gate_up_proj, self.down_proj, self.act_fn = gate_up_proj, down_proj, act_fn


class _Pool:
    def __init__(self, meta_layer, slots, template):
        self.S = slots
        self.arrays = [mx.zeros((slots, *shp), getattr(mx, dt.split(".")[-1])) for shp, dt in
                       zip(meta_layer["shapes"], meta_layer["dtypes"])]
        has_gs = template.gate_up_proj.global_scale is not None
        self.gs = [mx.zeros((slots,), mx.float32) for _ in range(2)] if has_gs else [None, None]
        mx.eval(self.arrays, [g for g in self.gs if g is not None])
        self.views = [_np(a).view(np.uint8).reshape(slots, -1) for a in self.arrays]
        self.gsv = [_np(g) if g is not None else None for g in self.gs]
        self.lru = collections.OrderedDict()   # (layer, e) -> slot
        self.free = list(range(slots))
        gu, dn = template.gate_up_proj, template.down_proj
        self.experts = _Experts(_PoolLinear(gu, self.arrays[0], self.arrays[1], self.gs[0]),
                                _PoolLinear(dn, self.arrays[2], self.arrays[3], self.gs[1]), template.act_fn)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.arrays)


class ExpertCache:
    def __init__(self, model, path, streamed, budget_gb, threads=8, nocache=True):
        path = Path(path)
        self.meta = json.loads(path.with_suffix(".json").read_text())["layers"]
        self.fd = os.open(path, os.O_RDONLY)
        if nocache:
            import fcntl
            fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.streamed = sorted(streamed)
        self.io = ThreadPoolExecutor(threads)
        L = _layers(model)
        # resident per-expert global scales of streamed layers
        self.gscale = {}
        for l in self.streamed:
            ex = L[l].mlp.experts
            if ex.gate_up_proj.global_scale is not None:
                self.gscale[l] = (np.array(ex.gate_up_proj.global_scale), np.array(ex.down_proj.global_scale))
        # split the budget over formats in proportion to their streamed bytes
        by_mode = collections.defaultdict(list)
        for l in self.streamed:
            by_mode[self.meta[str(l)]["mode"]].append(l)
        total = sum(len(ls) * self.meta[str(ls[0])]["E"] * self.meta[str(ls[0])]["rec"] for ls in by_mode.values())
        self.pools, self.pool_of = {}, {}
        for mode, ls in by_mode.items():
            m = self.meta[str(ls[0])]
            share = budget_gb * 1e9 * len(ls) * m["E"] * m["rec"] / total
            slots = min(len(ls) * m["E"], max(2 * m["E"], int(share // m["rec"])))   # >= 2 layers: prefill double buffer
            self.pools[mode] = _Pool(m, slots, L[ls[0]].mlp.experts)
            for l in ls:
                self.pool_of[l] = self.pools[mode]
        # prefill state: whole-layer buffers (E slots each) per pool, Belady over the visit order
        core = list(range(6, 18))
        order = list(range(6)) + core * 3 + list(range(18, 24))
        self.seq = [l for l in order if l in self.pool_of]
        self.pos = 0
        self.mode = "decode"
        self.loader = ThreadPoolExecutor(1)
        for p in self.pools.values():
            p.E = self.meta[str(next(l for l in self.streamed if self.pool_of[l] is p))]["E"]
            p.bufs = [None] * (p.S // p.E)   # per buffer: [layer, future]
        self.reset_stats()

    def reset_stats(self):
        self.stats = {"visits": 0, "misses": 0, "bytes": 0, "io_s": 0.0, "sync_s": 0.0}

    @property
    def pool_gb(self):
        return sum(p.nbytes for p in self.pools.values()) / 1e9

    def install(self, model, drop=True, async_layers=True):
        """Route the streamed layers' MoE through the pool; drop their resident experts."""
        for l in self.streamed:
            layer = _layers(model)[l]
            layer._ofl = (self, l)
            if drop:
                ex = layer.mlp.experts
                for m, p in PARTS:
                    setattr(getattr(ex, m), p, mx.zeros((1, 1, 1), getattr(getattr(ex, m), p).dtype))
        from . import prefill as inkling_prefill
        inkling_prefill.ASYNC_EACH_LAYER = async_layers
        mx.clear_cache()

    def _read(self, l, e, slot, pool):
        m = self.meta[str(l)]
        iov = []
        for v, shp in zip(pool.views, m["shapes"]):
            iov.append(memoryview(v[slot]))
        return os.preadv(self.fd, iov, m["base"] + e * m["rec"])

    def ensure(self, l, ids):
        """ids: np array of expert ids for layer l -> same-shape np array of slot ids."""
        pool = self.pool_of[l]
        uniq = np.unique(ids)
        need = set((l, int(e)) for e in uniq)
        miss = []
        for key in need:
            if key in pool.lru:
                pool.lru.move_to_end(key)
            else:
                miss.append(key)
        slots = {}
        for key in miss:
            if pool.free:
                s = pool.free.pop()
            else:
                for victim in pool.lru:
                    if victim not in need:
                        break
                else:
                    raise RuntimeError("pool smaller than one visit's experts")
                s = pool.lru.pop(victim)
            slots[key] = s
        if miss:
            t = time.perf_counter()
            futs = [self.io.submit(self._read, k[0], k[1], s, pool) for k, s in slots.items()]
            n = sum(f.result() for f in futs)
            self.stats["io_s"] += time.perf_counter() - t
            self.stats["bytes"] += n
            self.stats["misses"] += len(miss)
            gs = self.gscale.get(l)
            for (ll, e), s in slots.items():
                pool.lru[(ll, e)] = s
                if gs is not None:
                    pool.gsv[0][s], pool.gsv[1][s] = gs[0][e], gs[1][e]
        self.stats["visits"] += 1
        table = np.zeros(int(uniq.max()) + 1, np.uint32)
        for e in uniq:
            table[e] = pool.lru[(l, int(e))]
        return table[ids]

    def experts(self, l, idx):
        """Called while building layer l's graph: returns (pool experts, slot idx)."""
        t = time.perf_counter()
        mx.eval(idx)
        self.stats["sync_s"] += time.perf_counter() - t
        if idx.shape[0] > PREFILL_L:
            return self._prefill(l, idx)
        if self.mode != "decode":
            self._to_decode()
        slots = self.ensure(l, np.array(idx))
        return self.pool_of[l].experts, mx.array(slots, dtype=mx.uint32)

    # ---- prefill: every expert of a streamed layer, whole layers per buffer ----------------
    def _load_layer(self, l, b, pool):
        m, E = self.meta[str(l)], pool.E
        t = time.perf_counter()

        def rd(e0):
            n = 0
            for e in range(e0, min(E, e0 + 16)):
                n += self._read(l, e, b * E + e, pool)
            return n
        n = sum(f.result() for f in [self.io.submit(rd, e0) for e0 in range(0, E, 16)])
        gs = self.gscale.get(l)
        if gs is not None:
            pool.gsv[0][b * E:(b + 1) * E], pool.gsv[1][b * E:(b + 1) * E] = gs
        self.stats["bytes"] += n
        self.stats["pf_load_s"] = self.stats.get("pf_load_s", 0.0) + time.perf_counter() - t
        return n

    def _next_use(self, layer, pos):
        n = len(self.seq)
        for d in range(1, n + 1):
            if self.seq[(pos + d) % n] == layer:
                return d
        return n + 1

    def _issue(self, pool, b, l):
        pool.bufs[b] = [l, self.loader.submit(self._load_layer, l, b, pool)]

    def _prefill(self, l, idx):
        if self.mode != "prefill":   # decode cache -> layer buffers (contents dropped)
            for p in self.pools.values():
                p.bufs = [None] * len(p.bufs)
                p.lru.clear()
                p.free = list(range(p.S))
            self.mode = "prefill"
        n = len(self.seq)
        if self.seq[self.pos % n] != l:   # resync (first call, or an unexpected visit order)
            self.pos = next(i for i in range(self.pos, self.pos + n) if self.seq[i % n] == l)
        pos = self.pos
        pool = self.pool_of[l]
        cur = next((i for i, x in enumerate(pool.bufs) if x is not None and x[0] == l), None)
        if cur is None:
            cur = max(range(len(pool.bufs)), key=lambda i: n + 2 if pool.bufs[i] is None
                      else self._next_use(pool.bufs[i][0], pos))
            self._issue(pool, cur, l)
        t = time.perf_counter()
        pool.bufs[cur][1].result()
        self.stats["pf_wait_s"] = self.stats.get("pf_wait_s", 0.0) + time.perf_counter() - t
        # prefetch upcoming streamed layers into buffers whose layer is needed later (Belady)
        reserved = {id(pool): {cur}}
        for d in range(1, n):
            u = self.seq[(pos + d) % n]
            p = self.pool_of[u]
            res = reserved.setdefault(id(p), set())
            have = next((i for i, x in enumerate(p.bufs) if x is not None and x[0] == u), None)
            if have is not None:
                res.add(have)
                continue
            cand = [i for i in range(len(p.bufs)) if i not in res]
            if not cand:
                continue
            far = lambda i: n + 2 if p.bufs[i] is None else self._next_use(p.bufs[i][0], pos)
            v = max(cand, key=far)
            if far(v) <= d:
                continue
            self._issue(p, v, u)
            res.add(v)
        self.pos += 1
        self.stats["visits"] += 1
        return pool.experts, idx.astype(mx.uint32) + cur * pool.E

    def _to_decode(self):
        for p in self.pools.values():
            p.lru.clear()
            used = set()
            for b, x in enumerate(p.bufs):
                if x is None:
                    continue
                x[1].result()
                for e in range(p.E):
                    p.lru[(x[0], e)] = b * p.E + e
                    used.add(b * p.E + e)
            p.free = [s for s in range(p.S) if s not in used]
            p.bufs = [None] * len(p.bufs)
        self.mode = "decode"
