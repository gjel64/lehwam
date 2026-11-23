# LeHWAM

Hierarchical extension of LeWAM. Training and benchmarks on Push-T.
Every command is run from the repo root.

## 1. Install

With [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh` if it isn't installed):

```bash
uv venv --python 3.13          # .venv/ in the repo (ignored by git), python 3.13 is downloaded if needed
source .venv/bin/activate
uv pip install -r requirements.txt --torch-backend=auto   # torch wheel matching the CUDA driver
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"   # must print True
```

`torch==2.15.0` is only built for CUDA 13.2: `nvidia-smi` must show `CUDA Version: 13.2` or more.
With an older driver, the install fails (no torch 2.15.0 for its CUDA): change the pins in `requirements.txt` to
`torch==2.14.1` and `torchvision==0.29.1`, then install with `--torch-backend=cu126`.
Without CUDA, `scripts/train.py` silently falls back to the CPU.

## 2. Data

```bash
python scripts/prepare_pusht.py --cleanup
```

Downloads LeWAM's Push-T (13.8 GB) from Hugging Face, decompresses it (46 GB), and keeps the long episodes:
`data/pusht125.h5` + `data/decomp/pusht125/pixels.npy` (or `pusht200` when the frames of `pusht125` don't fit in RAM).
The script checks the disk and the RAM, and can be relaunched after a crash. `--cleanup` deletes the raw files once used.

## 3. Train and benchmark every run

The runs, benchmarks and GPUs are set at the top of `scripts/train_all.sh` (`GPUS`, `RUNS`, `BENCHS`, `COMMON`).
Activate the venv first (`source .venv/bin/activate`), or set `PYTHON=.venv/bin/python` in the script.

```bash
mkdir -p checkpoints
nohup bash scripts/train_all.sh > checkpoints/train_all.log 2>&1 &           # non-stop
nohup bash scripts/train_all.sh --night > checkpoints/train_all.log 2>&1 &   # weeknights + weekends only
tail -f checkpoints/train_all.log
```

Each run is trained, then benchmarked on every line of `BENCHS`, before the next run starts.

| Output | Where |
|---|---|
| checkpoints, log, training curves | `checkpoints/<run>/` (`best.pt`, `latest.pt`, `train.log`, `plots/train.png`) |
| benchmarks | `checkpoints/<run>/bench/<bench>/` |
| all the results | `checkpoints/results.csv` (`column -s, -t < checkpoints/results.csv`), `checkpoints/plots/bench.png` |

- Stop: `kill <pid of train_all.sh>` (or Ctrl-C). The next launch resumes every run from `latest.pt`.
- Retry a crashed run: `rm checkpoints/<run>/FAILED`. Redo a benchmark: `rm -r checkpoints/<run>/bench/<bench>`.
- Changed the overrides of a run that already started: `rm -r checkpoints/<run>`, otherwise it resumes the old one.

## 4. One run by hand

```bash
python -m scripts.train data.path_h5p=data/pusht125.h5 data.path_npy=data/decomp/pusht125/pixels.npy \
    data.ckpt_path=checkpoints/my_run/ 'data.Ks=[5,25,125]' 'model.emb_dims=[192,128,96]'

python scripts/benchmark.py data.path_h5p=data/pusht125.h5 data.ckpt_path=checkpoints/my_run/ \
    eval.inference_type=gradient_based eval.video=False
```

- Configs: `config/train.yaml`, `config/eval.yaml`, `config/task/`. Any value can be overridden on the command line
  (quote the lists: zsh treats `[...]` as a glob).
- `eval.inference_type`: `direct_policy` | `persistent_direct_policy` | `best-of-K` | `gradient_based`.
- Long horizon: `eval.random_start=False task.goal_offset_steps=200 task.eval_budget=400` (+ `eval.exec_actions=25` for `gradient_based`).
- The benchmark reads the architecture and `Ks` from the checkpoint, so they don't need to be passed again.

## GPU memory

At batch 128 in fp32, the training needs about 23 GB of activations with 3 levels (about 12 GB with 1 level).
`gradient_based` with 200 envs × k=32 needs up to about 17 GB. On a 24 GB GPU, add `train.batch_size=64` to `COMMON` in `scripts/train_all.sh`.
