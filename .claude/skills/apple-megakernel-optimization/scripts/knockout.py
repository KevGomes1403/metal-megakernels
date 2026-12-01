"""Knockout profiling for an instruction-stream GPU program (persistent megakernel).

The interpreter must treat an unknown opcode as a no-op that still runs its grid barrier.
For each op class, every instruction of that class is rewritten to NOP_OP and the program is
re-timed: cost(class) = full - knocked_out. Optionally "alone": only that class runs (all
others knocked out), minus the all-no-op time.

Use from your own harness:

    from knockout import knockout_table
    rows = knockout_table(prog, classify, run, nop_op=127, keep=lambda op: op == LOOP_OP, alone=True)

  prog      (n_instructions, width) integer numpy array; column 0 is the opcode
  classify  function(row) -> class name (str); the same name groups instructions
  run       function(prog_array) -> seconds per round (launch N rounds, return min over reps / N);
            it must reset any state the program mutates (positions, counters) before each launch
  keep      function(opcode) -> True for control instructions never to knock out (loops, end)

Caveats (from practice):
  * Knocking out an op whose outputs drive later data-dependent work (routing, plans, early
    exits) changes that later work; its "saved" time is then not its own cost.
  * "Alone" leaves state buffers stale (e.g. every MoE op sees the last plan in memory).
  * Knocked-out outputs must leave buffers valid (indices in range) and must not steer control
    flow, or the program can fault or loop differently.
  * Tiny ops read as noise (can be negative). Interleave and repeat before trusting < ~3%.
"""

import numpy as np


def knockout_table(prog, classify, run, nop_op=127, keep=lambda op: False, alone=False):
    prog = np.asarray(prog)
    classes = [None if keep(int(r[0])) else classify(r) for r in prog]
    full = run(prog)
    null = prog.copy()
    for i, c in enumerate(classes):
        if c is not None:
            null[i, 0] = nop_op
    floor = run(null)
    names = sorted({c for c in classes if c is not None})
    rows = []
    for name in names:
        ko = prog.copy()
        for i, c in enumerate(classes):
            if c == name:
                ko[i, 0] = nop_op
        saved = full - run(ko)
        a = None
        if alone:
            al = null.copy()
            for i, c in enumerate(classes):
                if c == name:
                    al[i] = prog[i]
            a = run(al) - floor
        rows.append({"class": name, "count": classes.count(name), "saved_s": saved, "alone_s": a})
    rows.sort(key=lambda r: -r["saved_s"])
    print(f"full {full * 1e3:.2f} ms/round; barriers + control only {floor * 1e3:.2f} ms")
    for r in rows:
        al = f"  alone {r['alone_s'] * 1e3:7.2f} ms" if r["alone_s"] is not None else ""
        print(f"  {r['class']:20s} x{r['count']:4d}  saved {r['saved_s'] * 1e3:7.2f} ms{al}")
    return {"full_s": full, "floor_s": floor, "classes": rows}
