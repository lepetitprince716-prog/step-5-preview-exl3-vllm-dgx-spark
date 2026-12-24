# Quantization runbook

How to rebuild the checkpoint on two DGX Sparks with the scripts in this repository. Run the commands in order on the
head Spark, and check each result before the next step. If a step fails, stop there: later steps read its output.

## Before you start

- Clone this repository to `~/step5` on the head. The scripts expect this path, and both machines must have the same
  home directory path.
- Put the official FP8 checkpoint of Step-5-Preview in `~/models/Step-5-Preview-FP8`.
- Make `ssh` work without a password in both directions, by name and by the addresses of the direct link between the
  Sparks. The commands call the machines `spark-head` and `spark-worker`. If yours have other names, set `A` and `B` for
  `run_pass1_2box.sh` and `run_p4_2box.sh`, and `WORKER` for `gpu_checks.sh` and `make_fabric_env.sh`.
- Build a Docker image for the encoding steps and tag it `dsv41-quant:dev` (or set `IMAGE`, and `QIMG` for
  `gpu_checks.sh`). It is not included here. It needs Python 3, PyTorch with CUDA, Triton, exllamav3 1.6.0, transformers
  and safetensors.
- Install `tmux` and `rsync` on both machines, and allow `sudo tee /proc/sys/vm/drop_caches` without a password:
  `guards.sh` drops the page cache during long jobs.
- Stop everything else that uses the GPUs. The scripts refuse to start while a GPU process is running.

The single-machine steps use this shell function:

```bash
mkdir -p ~/step5/{cal,plans} ~/step5/runs/{p0,p1}
runq() {   # runq [more docker options] IMAGE SCRIPT [arguments]
  docker run --rm --gpus all --user "$(id -u):$(id -g)" --entrypoint python3 -e HOME=/tmp \
    -e STEP5_CUDA_MEM_FRACTION=0.70 -v "$HOME/models/Step-5-Preview-FP8:/model:ro" -v "$HOME/step5:/q" \
    -v "$HOME/step5/cal:/cal:ro" -v "$HOME/step5/plans:/plan" -w /q "$@"
}
```

## 1. Calibration data

1. Put `STEPFUN_API_KEY=<your key>` in `~/step5/stepfun.env` and run `chmod 600` on it. Do not commit the file.
2. Generate the conversations. `PLATFORM` is `intl`, `cn` or `plan` (the default, a Step Plan subscription) and must match
   where the key was issued. `BUDGET` stops each of the two sets at that many US dollars (default 30).

   ```bash
   PLATFORM=intl nohup bash ~/step5/caldata/run_generate.sh > ~/step5/cal/generate-all.log 2>&1 &
   ```

   Done when the log shows `STAGE done` and both `DONE` lines report 0 err. Rerun the command to fill in missing ones.
3. Build the token sets. `--exllamav3` is the path of exllamav3's `standard_cal_data` inside your image:

   ```bash
   docker run --rm --entrypoint python3 --memory 16g -v ~/models/Step-5-Preview-FP8:/model:ro -v ~/step5:/q -w /q \
     dsv41-quant:dev caldata/build.py /model cal --conversations cal/base.jsonl cal/instruct.jsonl \
     --exllamav3 /usr/local/lib/python3.12/dist-packages/exllamav3/conversion/standard_cal_data
   ```

   Done when it prints two sha256 lines and `cal/` holds `cal.safetensors`, `panel.safetensors` and their two index files.

## 2. Copy everything to the worker

```bash
ssh spark-worker mkdir -p models
rsync -a --info=progress2 ~/models/Step-5-Preview-FP8/ spark-worker:models/Step-5-Preview-FP8/
rsync -a --exclude runs --exclude stepfun.env --exclude 'cal/*.jsonl' ~/step5/ spark-worker:step5/
docker save dsv41-quant:dev | ssh spark-worker docker load
```

On both machines, pull the serving image:
`docker pull ghcr.io/0xsero/step-5-preview-spark@sha256:4e28f849a414a483b44be50a09198d76cbc859096b354796dc25ee2159e05a5e`

## 3. GPU checks

Run `bash ~/step5/serve/gpu_checks.sh <n>` for one check at a time, in this order. Each must print `PASS`.

| Check | What it tests |
|---|---|
| 1 | exllamav3 versions and kernels in both images (the serving image has 1.5.3) |
| 6 | the serving image tokenizes like `tokenizer.json` |
| 3 | the 23 `ssmax_s` tensors are constant, so they can be dropped |
| 4 | one layer against the official reference, and the encoding error of one expert at 3 bits |
| 5 | weights encoded with exllamav3 1.6.0 decode bit for bit in the serving image |
| 2 | memory and speed of a random checkpoint on both machines (five starts, 1.5 to 2 hours) |

Check 2 needs `serve/launch2.sh` from the checkpoint's Hugging Face page, copied into `~/step5/serve/`, and the network
settings: run `IF=<network interface> bash ~/step5/serve/make_fabric_env.sh`, then correct the RoCE device names in
`~/step5/fabric.env` (`rdma link` lists them). Start it with `FABRIC_ENV=$HOME/step5/fabric.env`. If a node keeps less
than 4 GiB of free memory, choose a lower `--bpw` in step 4.

## 4. Statistics and bit allocation

Run `bash ~/step5/guards.sh start` on both machines first. Then, on the head:

1. Activation statistics, about 1.5 to 2.5 hours. Done when `runs/p0/stats/` has one file for each of the 88 layers.

   ```bash
   runq -v ~/step5/runs/p0:/out dsv41-quant:dev p0_stats.py /model /cal/cal.safetensors /out/stats \
     --index /cal/cal_index.json --stream-dir /out/stats/stream --keep-stream-layers 3,30,60,89
   runq -v ~/step5/runs/p0:/out dsv41-quant:dev p0b_merge_stats.py /out/stats_w /out/stats
   ```
2. Layer sensitivity, about 2 to 3 hours. It does not need step 1, so it can run on the worker at the same time; define
   `runq` there too and copy `runs/p1/alpha.json` back. Done when `alpha.json` covers layers 3 to 90.

   ```bash
   runq -v ~/step5/runs/p1:/out dsv41-quant:dev p1_sensitivity.py /model /cal/cal.safetensors /out/alpha.json \
     --seqs 16 --len 512 --sigma 0.1 --work /out/sens_work
   ```
3. Error per bit width, about 1 to 2 hours. Done when `rel_err.json` has all four probe layers.

   ```bash
   runq -v ~/step5/runs/p0:/stats:ro -v ~/step5/runs/p1:/out dsv41-quant:dev p1b_relerr.py /model \
     /cal/cal.safetensors /stats/stats/stream /out/rel_err.json --layers 3,30,60,89 --experts 64 --ks 2,3,4,5 \
     --alpha /out/alpha.json --swap-kl-layer 30
   ```
4. The plan. Done when the printed size per node fits the memory found in check 2.

   ```bash
   runq -v ~/step5/runs/p0:/stats -v ~/step5/runs/p1:/p1:ro dsv41-quant:dev p2_allocate.py /stats/stats_w \
     --alpha /p1/alpha.json --bpw 2.4 --decode-bpw 2.6 --rel-err /p1/rel_err.json --super-share 0.20 --super-k 5 \
     --super-max --layer-guard 5,4 --floor-layers 88-90:3 --max-kinds 3 --attn-k 4 --shared-k 4 --mlp-k 4 \
     -o /plan/plan.json
   rsync -a ~/step5/plans/ spark-worker:step5/plans/
   ```

## 5. Encoding

1. Experts, half of each layer per machine, 15 to 25 hours. `FAB_IF` is the network interface between the Sparks. The same
   command resumes after an interruption.

   ```bash
   FAB_IF=<network interface> PLAN=$HOME/step5/plans/plan.json bash ~/step5/run_pass1_2box.sh
   ```

   Progress is in `runs/p1/pass1.p0.stdout` on the head and `pass1.p1.stdout` on the worker. Done when both end with
   `P1_EXIT=0` and both machines have 176 `layer_*.part*.safetensors` files.
2. Attention, shared expert and dense layers, at three bit widths. Done when `runs/p4/dense.p0.stdout` on the head and
   `dense.p1.stdout` on the worker end with `P4_EXIT=0`. Then copy the worker's half to the head.

   ```bash
   PLAN=$HOME/step5/plans/plan.json bash ~/step5/run_p4_2box.sh
   rsync -a spark-worker:step5/runs/p4/ ~/step5/runs/p4/
   ```
3. Assemble one checkpoint per bit width. Done when each `runs/p5/p5.*.stdout` ends with `P5_EXIT=0` and `verify.py`
   prints `OK`.

   ```bash
   bash ~/step5/run_p5_all.sh
   python3 ~/step5/serve/verify.py --body-format exl3 ~/models/step5-exl3-b566
   ```
4. Compare them with the official model on the held-out panel. The published checkpoint is `b566` (`notes/panel.md`).

   ```bash
   cd ~/step5 && bash run_p6.sh ref ref && bash run_p6_chain.sh
   python3 p6_summary.py runs/p6/b444 runs/p6/b566 runs/p6/b688
   ```
5. Copy the checkpoint you chose to the worker:
   `rsync -a ~/models/step5-exl3-b566/ spark-worker:models/step5-exl3-b566/`

## 6. Serving

With `serve/launch2.sh` and `fabric.env` from section 3:

```bash
FABRIC_ENV=$HOME/step5/fabric.env MODEL_DIR=$HOME/models/step5-exl3-b566 bash ~/step5/serve/launch2.sh start
python3 ~/step5/serve/smoke.py --long 20000
```

If it does not start, try once with `ROCE=0`. One request can use up to 131,072 tokens; 262,144 do not fit in memory.
`notes/serving.md` has the measured speed and memory, and the README explains how to repeat the speed test and add the
faster kernels.
