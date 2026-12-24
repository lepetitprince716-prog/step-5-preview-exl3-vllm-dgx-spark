# Serving measurements, 2026-10-17

Checkpoint `step5-exl3-b566` (body 5/6/6) on two Sparks: `spark-head` runs rank 0, `spark-worker` rank 1.
`serve/launch2.sh start` with the defaults: TP2, expert TP, body exl3, MTP k=2, RoCE all-reduce on, KV 8e9 B per rank,
max model len 131072, max 4 seqs, batch 4096.

| Item | Result |
|---|---|
| first boot | ready after 769 s (compile cache cleared) |
| MemAvailable after boot | head 5.2 GiB, worker 6.5 GiB (floor 4) |
| smoke (`serve/smoke.py --long 20000`) | chat OK; tool call parsed (`get_weather`, `{"city": "Paris"}`); reasoning split from content; 25,526-token prompt prefilled in 30.8 s |
| decode, kit_bench set b, 384 tokens, 2 reps (`serve/decode_bench.py`) | median 25.0 tok/s (code 25.4, prose 21.7, structured 25.0), TTFT 0.3 s |
| MTP k=2 | mean acceptance length 2.59-2.66 of 3 (vLLM SpecDecoding metrics), generation throughput 24.3-24.7 tok/s single stream |
| prefill, kit_bench | 8192: 1003 tok/s (TTFT 8.2 s); 32768: 899 tok/s (36.4 s); 126976: 662 tok/s (191.8 s) |

Notes:
- kit_bench is [TensorFold's benchmark client](https://github.com/bertholomus/TensorFold/blob/8b1fe210d5e0d68e0cdb3b14755c135465c9ffa8/tools/dsv41/kit_bench.py).
  Its decode command sees no samples on this model: the image's vLLM streams the thinking as `delta.reasoning`
  and kit_bench only times `delta.content` chunks. `serve/decode_bench.py` wraps it (same prompts, same tok/s formula).
- Two greedy runs of the same prompt differ in text (kit_bench `identical_texts: false`): MTP verification and batching
  are not bit-reproducible run to run.
- 262K context is out at this memory: KV 8e9 holds about 178K tokens per rank; 262144 needs about 11.7e9 and the head
  has 5.2 GiB left. Per-request cap stays 131072.
- MTP k=3 was not tested (the model has 3 MTP layers).

## Decode speed work, 2026-10-18

The runs were started with `serve/exp_cfg.sh` (which calls `serve/exp_launch.py`) and compared with `serve/cmp_runs.py`.
Sets a and b are kit_bench's two prompt sets.

| run | set b tok/s (acceptance) | set a | 2 / 4 streams | prefill 8K / 32K |
|---|---|---|---|---|
| base (`launch2.sh` defaults) | 24.94 (2.473) | - | 34.0 / 50.7 | 989 / 907 |
| cfgB: dual-HCA NCCL, 4096-token prefill chunks, skinny router / g_proj / draft heads | 26.99 (2.501) | 25.52 | 35.0 / 51.5 | 1046 / 1019 |
| cfgE: cfgB + int8 draft heads and MTP blocks (`STEP5_SKINNY=router,gproj,draft8,mtp8`) + `ST_EXL3_PREP=1` | 28.24 (2.467) | 27.97 | 37.5 / 54.0 | 1076 / 1019 |
| cfgT: cfgE + `ST_EXL3_TF=1` (TensorFold's grouped EXL3 experts below 64 tokens) | 41.13 (2.472) | 37.82 | 53.2 / 73.8 | 1073 / 1013 |

- cfgT's step is about 60 ms (acceptance / tok/s) against cfgE's 87.4 ms; prefill is unchanged (chunks of 64 tokens or
  more keep st_moe_ext). Ready after 625 s; MemAvailable head 5.4 GiB, worker 7.1 GiB.
- The kernel (`patch/step5_spark/tf_exl3/`, provenance and changes in its `PROVENANCE.md`): one set of three launches
  covers every bit width of a layer, the SwiGLU and the routing-weighted combine run inside, 206-229 GB/s from DRAM. On
  four real layers (`patch/tests/tf_moe_check.py`) it is 2.1-2.8x faster than the exl3_moe buckets at 1 token and
  1.5-2.0x at 3 tokens, and its error against float64 is about a third of theirs (rms 3.4e-4 to 4.3e-4 against
  9.1e-4 to 9.6e-4).
- cfgT's launch: `exp_cfg.sh cfgT --env STEP5_SKINNY=router,gproj,draft8,mtp8 --env ST_EXL3_PREP=1 --env ST_EXL3_TF=1`
  with `--mount` of `patch/step5_spark/{exl3_quant.py,moe_prep.py,tf_exl3}` onto the image's `step5_spark` package.
- KL against the teacher (`serve/kld_capture.py` on the head, `patch/kld_eval.py` in the image): every 6th panel
  sequence (29 sequences, every domain, 65,498 scored positions), captured from two instances without MTP or prefix
  caching in 48-token prefill chunks, so every MoE call takes the decode-path kernel. A = the exl3_moe buckets (cfgE's
  kernel at up to 48 rows; its rows alone, inside 12 and inside 48 differ by about 1e-7 relative in
  `tf_moe_check.py`, so A stands for cfgE's decode), B = TF.

  | run | KL mean | KL p99 | top-1 | NLL (teacher 0.4907 here) |
  |---|---|---|---|---|
  | A exl3_moe | 0.01945 | 0.2321 | 0.9570 | 0.5064 |
  | B TF | 0.01964 | 0.2316 | 0.9569 | 0.5061 |

  B - A = +0.00019 (+1.0 % of A), standard error 0.00014 with the sequences as clusters (1.4 SE): no measurable
  difference; B is lower in 13 of 29 sequences; the two argmaxes agree at 98.65 % of positions. The layer-streamed
  reference's b566 KL (0.02047, `notes/panel.md`) covers the whole panel, so it is not the same set of positions.
- Capture layout, checked by `kld_capture.py check` on every sequence: each engine step writes a one-row sampling call
  and then the step's prompt-logprob rows. The sampling row agrees with the block's last row within fp16 tolerance, not
  bit for bit (a one-row lm_head call rounds differently). Both ranks write captures (the logits are all-gathered);
  the head's copy is used.
- Greedy texts: cfgT twice 6/6 identical; cfgE against cfgT 1/6 (they split at near-tie wording). cfgE's own
  run-to-run repeatability was not measured, so the 6/6 says nothing about the old kernel.
