# Step-5-Preview EXL3 on two DGX Sparks

Code behind [kefallrain/Step-5-Preview-EXL3-2.4bpw-2xSpark](https://huggingface.co/kefallrain/Step-5-Preview-EXL3-2.4bpw-2xSpark),
a 2.4 bpw EXL3 quantization of [stepfun-ai/Step-5-Preview](https://huggingface.co/stepfun-ai/Step-5-Preview) (604B
total, 27B active) that serves on two NVIDIA DGX Spark (GB10, 128 GB each) with vLLM tensor parallel 2:

- the quantization pipeline that produced the checkpoint (calibration set, statistics, per-expert bit allocation,
  sequential EXL3 encoding, assembly, KL evaluation);
- patches to the [0xSero step5_spark](https://huggingface.co/0xSero/Step-5-Preview-Spark) vLLM plugin that make
  decode 65 % faster, including a vendored copy of TensorFold's grouped EXL3 routed-experts kernel;
- the benchmark, smoke-test and KL-capture scripts behind the numbers below, and the measurement notes.

The model card on Hugging Face describes the checkpoint itself (files, recipe, fidelity, task benchmarks).

## Decode speed

Each row adds one change to the row above it, on the same two Sparks and the same checkpoint. Every run generates 384
tokens per request with multi-token prediction (MTP, two draft tokens per step).

| Configuration | 1 stream, tok/s | 2 / 4 streams, tok/s total | prefill 8K / 32K, tok/s |
|---|---|---|---|
| plugin as shipped | 24.9 | 34.0 / 50.7 | 989 / 907 |
| + both network ports, larger prefill chunks, faster small-matrix kernels | 27.0 | 35.0 / 51.5 | 1046 / 1019 |
| + int8 draft layers, faster expert routing | 28.2 | 37.5 / 54.0 | 1076 / 1019 |
| + TensorFold expert kernel for batches under 64 tokens | **41.1** | **53.2 / 73.8** | 1073 / 1013 |

The settings behind the last row are listed under [Using the serving patches](#using-the-serving-patches);
`notes/serving.md` has the settings of the other rows. A decode step takes about 60 ms, against 87 ms before the last
change. MTP still accepts 2.47 tokens per step out of 3.

To repeat the measurement, download TensorFold's [`kit_bench.py`](https://github.com/bertholomus/TensorFold/blob/8b1fe210d5e0d68e0cdb3b14755c135465c9ffa8/tools/dsv41/kit_bench.py)
and run `python3 serve/decode_bench.py --kit kit_bench.py --set b --tokens 384 --reps 2` on the head node. Prompt set b
is a coding task, a short essay and a counting task.

## Output fidelity of the serving engine

The kernel change was checked against the teacher (the official FP8 model run through the reference implementation)
on every 6th sequence of the held-out panel: 29 sequences, 65,498 scored positions, captured from the serving engine
itself without MTP or prefix caching, in 48-token prefill chunks so that every MoE call takes the decode-path kernel.

| Routed-experts kernel | KL mean | KL p99 | top-1 | NLL (teacher 0.4907) |
|---|---|---|---|---|
| exllamav3 `exl3_moe` (as shipped) | 0.01945 | 0.2321 | 95.70 % | 0.5064 |
| TensorFold grouped (`ST_EXL3_TF=1`) | 0.01964 | 0.2316 | 95.69 % | 0.5061 |

The difference is +0.00019 (+1.0 %) with a standard error of 0.00014 (sequences as clusters): no measurable change.
Per layer, the TensorFold path is closer to a float64 reference than the shipped one (rms error 3.4-4.3e-4 against
9.1-9.6e-4, `serve/patch/tests/tf_moe_check.py`).

## Using the serving patches

The serving image is `ghcr.io/0xsero/step-5-preview-spark@sha256:4e28f849a414a483b44be50a09198d76cbc859096b354796dc25ee2159e05a5e`.
The patches replace files of its `step5_spark` package by read-only bind mounts, so the image stays unchanged.

1. Build the TensorFold extension once on a Spark: `bash serve/patch/step5_spark/tf_exl3/build.sh` runs the build
   inside the serving image (sm_121, about 4 minutes, no GPU needed) and leaves `_C.cpython-312-aarch64-linux-gnu.so`
   beside the sources. Copy the `tf_exl3` directory with the module to the same path on the second Spark.
   To check the kernel against the shipped one on real layers, with this repository at `~/step5` and no server running:
   `bash serve/patch/run_in_image.sh python3 /patch/tests/tf_moe_check.py /patch /models/<checkpoint directory>`
   (`/models` is `~/models`).
2. Add to both ranks' `docker run`:

   ```text
   -e NCCL_IB_HCA=<both RoCE devices from `rdma link`, comma-separated>
   -e ST_EXL3_ST_CHUNK_TOKENS=4096
   -e STEP5_SKINNY=router,gproj,draft8,mtp8
   -e ST_EXL3_PREP=1
   -e ST_EXL3_TF=1
   -v <repo>/serve/patch/step5_spark/<name>:/usr/local/lib/python3.12/dist-packages/step5_spark/<name>:ro
   ```

   with one `-v` for each of `skinny.py`, `step5.py`, `step5_mtp.py`, `exl3_quant.py`, `moe_prep.py` and `tf_exl3`.
   The patched files must exist at the same path on both nodes.

The two-node launcher (`serve/launch2.sh`) ships with the checkpoint on Hugging Face and does not include the lines
above. Copy it into `serve/` here, next to the `verify.py` it calls. To compare settings, `serve/exp_launch.py` clones the
two running containers with the edits you name. `serve/kld_capture.py` and `serve/patch/kld_eval.py` measure the serving
engine's KL as in the table above.

## Reproducing the quantization

`RUNBOOK.md` lists every step in order with its command and completion check. The encoding steps need a Docker image with
exllamav3 1.6.0 that you build yourself. In short:

| Step | Script | What it does |
|---|---|---|
| 0 | `caldata/` | calibration conversations (published sudoingx prompts, answers from the official API) and token sets |
| 1 | `p0_stats.py`, `p0b_merge_stats.py` | per-layer activation statistics and expert Hessians from the FP8 teacher |
| 2 | `p1_sensitivity.py`, `p1b_relerr.py` | per-layer output-noise sensitivity and measured per-K expert error |
| 3 | `p2_allocate.py` | per-expert bit allocation at 2.4 bpw (`p2_uniform.py`: uniform control) |
| 4 | `p3_pass1.py`, `run_pass1_2box.sh` | sequential EXL3 encoding of the experts, half of each layer per machine |
| 5 | `p4_dense.py`, `run_p4_2box.sh` | EXL3 encoding of the attention, shared-expert and dense projections |
| 6 | `p5_assemble.py` | checkpoint assembly (`serve/verify.py` checks it) |
| 7 | `p6_kld.py` | KL, top-1 and NLL against the teacher on the held-out panel |

The calibration data is not included; step 0 generates it with your own StepFun API key. `tests/` holds the CPU tests
(`python3 -m pytest -m 'not gpu'`) and the single-layer GPU checks. `notes/` holds the measurements: `serving.md` for the
speed and KL work above, `panel.md` for fidelity, `evals.md` for task benchmarks and `gpu_checks.md` for the checks run
before quantizing. The scripts call the two machines `spark-head` and `spark-worker`; replace these with your host names.

## License

Apache License 2.0 (`LICENSE`); third-party code keeps its own SPDX headers and notices (`NOTICE`,
`serve/patch/step5_spark/tf_exl3/`). The model weights are not here; they are distributed with the checkpoint under
the StepFun Community License.
