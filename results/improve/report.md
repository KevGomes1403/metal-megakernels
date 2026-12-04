# mkc improve, 2026-12-03 15:34

24 cases, 22 faster than stock, 2 not, 0 incorrect.

## Decisions

- ('spec', 'qwen3-8b', 2, 854): no knob change helps
- ('decode', 'qwen3-4b'): kept new profile (model's cases 1.005x on the scorecard)
- time budget of 35.0 min used up with 1 searches left

## Still not faster than stock (knobs exhausted unless the budget ran out)

- qwen3-8b+qwen3-0.6b code: 0.996x (IQR 0.980-0.999) tie, best k ours/stock 2/2
- qwen3-8b ctx64: 1.015x (IQR 0.990-1.027) tie

## roofline qwen3-8b, ctx 64

```
GPU idle utilization samples [86, 0, 0], copy 126 GB/s -> OK
GPU idle utilization samples [96, 0, 43], copy 116 GB/s -> OK

qwen3-8b ctx 64: ours 35.58 ms/token, stock 36.98, weight floor 33.47 ms (4.268 GB at 127.5 GB/s)
op class                                             inst      ms       MB   GB/s  gap ms
attn_p1_32_8_16_4_n48                                  36    0.91      9.4   10.4    0.83
glu_q4_k4096_g32r1_dy_a16                              36   16.80   2038.7  121.3    0.81
gemv_q4_k4096_n_dy_g32r1_a16                          108    4.52    510.5  112.9    0.52
gemv_q4_k12288_r_dy_g32r1_a16                          36    8.31   1019.2  122.7    0.31
lmhead_q4_k4096_g32r1_dy_a16                            1    2.83    350.1  123.8    0.08
gemv_q4_k4096_r_dy_g32r1_a16                           36    2.73    339.7  124.3    0.07
attn_p2_32_16_n48                                      36   -0.08      0.0    nan   -0.08
(everything else: small ops, barriers, loop)                -0.45

```
