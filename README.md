# LeHWAM

## Hierarchical World–Action Models with Recursive Latent Subgoal Flows

Hierarchical extension of LeWAM. Training and benchmarks on Push-T.
Run every command from the repo root.

## 1. Install

With [uv](https://docs.astral.sh/uv/) (to install it: `curl -LsSf https://astral.sh/uv/install.sh | sh`):

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt --torch-backend=auto   # installs the torch wheel that matches the CUDA driver
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"   # must print True
```

`torch==2.15.0` exists only for CUDA 13.2: `nvidia-smi` must show `CUDA Version: 13.2` or higher.
With an older driver, there is no torch 2.15.0 for its CUDA version. The install does not always fail: it can install
a CPU-only torch. The check above then prints `False None` (seen with `CUDA Version: 12.8`).
In that case, change the pins in `requirements.txt` to `torch==2.14.1` and `torchvision==0.29.1`, then install with
`--torch-backend=cu126`.
Without CUDA, `scripts/train.py` uses the CPU and gives no warning.

## 2. Data

```bash
python scripts/prepare_pusht.py --cleanup
```

The script:

1. downloads the LeWAM Push-T dataset from Hugging Face (13.8 GB, 18,685 episodes, 2.34 M frames of 3 × 224 × 224),
2. decompresses it (46.3 GB),
3. keeps the long episodes in `data/pusht<H>.h5`,
4. writes their uncompressed frames to `data/decomp/pusht<H>/pixels.npy`.

`--cleanup` deletes the raw files after use.

| Dataset | Episodes | Frames | `pusht<H>.h5` | `pixels.npy` | Peak disk with `--cleanup` | Without `--cleanup` |
|---|---|---|---|---|---|---|
| `pusht125` (episodes ≥ 126 frames) | 8,888 | 1.39 M | 21.8 GB | 208.9 GB | **231 GB** (`.h5` + `.npy`, kept) | 291 GB |
| `pusht200` (episodes ≥ 201 frames) | 505 | ~0.13 M | ~2 GB | ~19 GB | 60 GB (zst + raw h5, then ~21 GB kept) | ~81 GB |

The default (`--horizon auto`) selects `pusht125` if its `pixels.npy` fits in 70 % of the RAM (about 300 GB of RAM
or more). Else it selects `pusht200`.
**The choice looks only at the RAM, not at the disk.** On a machine with a lot of RAM and less than 231 GB of free
disk, the script selects `pusht125` and stops at the last step (`not enough disk`). Each step checks the free disk
before it writes, and the script restarts at the first missing file. If the disk is too small:

- Keep `pusht125` and put its frames on another disk (≥ 209 GB free). Then run the same command again:
  ```bash
  rmdir data/decomp/pusht125 2>/dev/null; mkdir -p data/decomp /other/disk/pusht125   # this dir is empty after the failure
  ln -s /other/disk/pusht125 data/decomp/pusht125
  ```
- Or prepare `pusht200`: `python scripts/prepare_pusht.py --horizon 200 --cleanup`. If `data/pusht125.h5` exists,
  `python scripts/prepare_pusht.py --horizon 200 --full_h5 data/pusht125.h5` builds `pusht200` from it, with no new
  download (then `rm data/pusht125.h5`). `pusht200` has about 18× fewer episodes and 11× fewer frames.

`scripts/train_all.sh` uses `pusht125` if `data/decomp/pusht125/pixels.npy` exists, else `pusht200`.
Each run also needs about 0.3 GB of disk for its checkpoints (`latest.pt` with the AdamW state: ~0.25 GB,
`best.pt`: ~0.08 GB). Add the size of the venv.

## 3. Train and benchmark every run

Set the runs, seeds, benchmarks and GPUs at the top of `scripts/train_all.sh` (`GPUS`, `RUNS`, `SEEDS`, `BENCHS`,
`COMMON`). Each run is trained once per seed: `checkpoints/<run>/` for the first seed, `checkpoints/<run>_s<seed>/`
for the others. Every seed uses the same train/val episodes (`data.split_seed`).
Activate the venv first (`source .venv/bin/activate`), or set `PYTHON=.venv/bin/python` in the script.

```bash
mkdir -p checkpoints
nohup bash scripts/train_all.sh > checkpoints/train_all.log 2>&1 &           # non-stop
nohup bash scripts/train_all.sh --night > checkpoints/train_all.log 2>&1 &   # weeknights and weekends only
tail -f checkpoints/train_all.log
```

The script trains each run, then benchmarks it on every line of `BENCHS`, before it starts the next run.

| Output | Where |
|---|---|
| checkpoints, log, training curves | `checkpoints/<run>/` (`best.pt`, `latest.pt`, `train.log`, `plots/train.png`) |
| benchmarks | `checkpoints/<run>/bench/<bench>/` |
| all the results | `checkpoints/results.csv` (`column -s, -t < checkpoints/results.csv`), `checkpoints/plots/bench.png` |

- Stop: `kill <pid of train_all.sh>` (or Ctrl-C). The next launch resumes every run from `latest.pt`.
- Retry a crashed run: `rm checkpoints/<run>/FAILED`. Redo a benchmark: `rm -r checkpoints/<run>/bench/<bench>`.
- If you change the overrides of a run that already started: `rm -r checkpoints/<run>`. Else the old run resumes.

## 4. One run by hand

```bash
python -m scripts.train data.path_h5p=data/pusht125.h5 data.path_npy=data/decomp/pusht125/pixels.npy \
    data.ckpt_path=checkpoints/my_run/ 'data.Ks=[5,25,125]' 'model.emb_dims=[192,128,96]'

python scripts/benchmark.py data.path_h5p=data/pusht125.h5 data.ckpt_path=checkpoints/my_run/ \
    eval.inference_type=gradient_based eval.video=False
```

- Configs: `config/train.yaml`, `config/eval.yaml`, `config/task/`. You can override any value on the command line.
  Put the lists in quotes: zsh reads `[...]` as a glob.
- `eval.inference_type`: `direct_policy` | `persistent_direct_policy` | `best-of-K` | `gradient_based`.
- Long horizon: `eval.random_start=False task.goal_offset_steps=200 task.eval_budget=400`. For `gradient_based`,
  also add `eval.exec_actions=25`.
- The benchmark reads the architecture and `Ks` from the checkpoint. You do not need to pass them again.

## 5. GPU memory

At batch 128 in fp32, the training needs about 23 GB of activations with 3 levels (about 12 GB with 1 level).
On a 24 GB GPU, add `train.batch_size=64` to `COMMON` in `scripts/train_all.sh`.

`gradient_based` optimizes 200 envs × k=32 = 6,400 plans. It runs the forward/backward of the plans in chunks of
`model.planning.gd_chunk` (default 1,600), with the same result. All 6,400 plans at once (`gd_chunk=0`) need about
17 GB with 5 chunks of rollout, and more than 44 GB with the 10 chunks of LeWAM alone on Long-200 (OOM). If a
benchmark runs out of memory, lower `gd_chunk`.
