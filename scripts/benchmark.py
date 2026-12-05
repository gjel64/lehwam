"""Goal-reaching benchmark of a leHWAM checkpoint (or an old leWAM checkpoint).

Same protocol as scripts/eval_lewam.py in LeWAM:
    - Start at a random step of a dataset episode. The goal is the frame goal_offset_steps later.
    - The policy has eval_budget actions to reach the goal. It replans every exec_actions actions.
    - Success: the env reports that the goal is reached.

Usage:
    python scripts/benchmark.py                                             # pusht, gradient_based, best.pt
    python scripts/benchmark.py eval.inference_type=direct_policy
    python scripts/benchmark.py task=tworoom eval.inference_type=best-of-K eval.ckpt=latest
    python scripts/benchmark.py model.planning.k=64 model.planning.n_gd_step=10
    for s in 42 0 1; do python scripts/benchmark.py seed=$s eval.num_eval=50; done   # 50 episodes x 3 seeds, as in the paper

Long horizon (as in LeWAM):
    eval.random_start=False eval.min_episode_len=101 eval.exec_actions=25 task.goal_offset_steps=H task.eval_budget=2H

Outputs:
    - results.txt, result.json and videos in eval.out_dir (default: outputs/eval/<task>/<inference_type>/)
    - one line in eval.summary_csv, if set (scripts/train_all.sh sets it to checkpoints/results.csv)

The architecture (model.*, except model.planning) comes from the ckpt if the ckpt has it (train.py saves it as model_cfg).
"""

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import h5py
import hdf5plugin  # noqa: F401  registers the blosc filter of the h5 frames
import hydra
import numpy as np
import torch
import stable_worldmodel as swm
import stable_worldmodel.data.formats.hdf5  # noqa: F401  registers the HDF5 format
from stable_worldmodel.data import HDF5Dataset
from omegaconf import DictConfig, OmegaConf
from torchvision.transforms import v2 as transforms

from src.model.lehwam import leHWAM
from src.eval.policy import LeWAMPolicy

# Defaults for the old leWAM ckpts. They come from before leHWAM and do not save Ks and h_max.
OLD_KS, OLD_H_MAX = [5], 10


# ------------------------------------------------ Utils ------------------------------------------------


def get_dataset(path, keys_to_cache):
    """Open the h5 as a swm HDF5Dataset with only the per-step columns, as in LeWAM.

    A per-episode column (ep_len, ep_offset, ...) would cause an IndexError in get_row_data.
    """
    with h5py.File(path, "r") as f:
        n_rows = len(f["step_idx"])
        keys = [k for k in f.keys() if k not in ("ep_len", "ep_offset") and f[k].shape[:1] == (n_rows,)]
    return HDF5Dataset(path=path, keys_to_load=keys, keys_to_cache=keys_to_cache)


def sample_eval_episodes(dataset, num_eval, seed, goal_offset_steps, random_start=True, min_episode_len=0):
    """Draw num_eval (episode, start step) pairs with the seed. The goal is goal_offset_steps after the start.

    Episodes that are too short to reach the goal are removed. random_start=False keeps only the first frame of
    each episode (long-horizon protocol). min_episode_len removes the shorter episodes.
    The draw is the same as in LeWAM (and LeWM): the same seed gives the same episodes, so the comparison is fair.

    Returns:
        episodes, starts: lists of episode indices and start steps.
    """
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    row_ep = np.asarray(dataset.get_col_data(col)).reshape(-1)              # episode of each row
    row_step = np.asarray(dataset.get_col_data("step_idx")).reshape(-1)     # step of each row in its episode
    ep_ids = np.unique(row_ep)
    lengths = np.array([row_step[row_ep == e].max() + 1 for e in ep_ids])
    row_len = lengths[np.searchsorted(ep_ids, row_ep)]                      # length of the episode of each row

    # a start is valid if the goal is in the episode
    valid = (row_step <= row_len - goal_offset_steps - 1) & (row_len >= min_episode_len)
    if not random_start:
        valid &= row_step == 0 # only the first frame of each episode (long-horizon protocol)
    valid = np.nonzero(valid)[0]
    assert len(valid) > num_eval, f"only {len(valid)} valid starts for {num_eval} episodes"

    rng = np.random.default_rng(seed)
    # len(valid) - 1 gives the same draw as LeWAM/LeWM
    picks = rng.choice(len(valid) - 1 if random_start else len(valid), size=num_eval, replace=False)
    picks = np.sort(valid[picks]) # sort for the h5 reads
    rows = dataset.get_row_data(picks)
    return rows[col].tolist(), rows["step_idx"].tolist()


# ------------------------------------------------ Benchmark ------------------------------------------------


@hydra.main(config_path="../config", config_name="eval")
def benchmark(cfg : DictConfig):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    # --- Load config
    eval_cfg, task_cfg = cfg["eval"], cfg["task"]
    torch.manual_seed(cfg.seed) # flow-matching noise
    np.random.seed(cfg.seed)

    # --- Load model
    s = torch.load(ROOT / cfg.data.ckpt_path / f"{eval_cfg.ckpt}.pt", map_location=device)
    Ks, h_max = list(s.get("Ks", OLD_KS)), s.get("h_max", OLD_H_MAX) # values of the training run
    stride = Ks[0] # K^0, the LeWAM frameskip
    model_cfg = cfg.model
    if "model_cfg" in s: # architecture of the training run (a wrong n_head would load with no error), planning params of this eval
        model_cfg = OmegaConf.merge(OmegaConf.create(s["model_cfg"]), {"planning": cfg.model.planning})
    model = leHWAM(model_cfg, len(s["action_mean"]), device, Ks, h_max).to(device)
    if any(k.startswith("lewam.") for k in s["model"]):
        model.load_state_dict(s["model"])
    else: # old leWAM ckpt: its weights go into leHWAM.lewam
        model.lewam.load_state_dict(s["model"])
    model.eval().requires_grad_(False) # gradient_based only needs grads on the actions
    print(f"[LOG]: {eval_cfg.ckpt}.pt loaded (epoch {s['epoch']}) | Ks {Ks} | h_max {h_max} | emb_dims {list(model_cfg.emb_dims)}"
          + ("" if "model_cfg" in s else " (architecture from the config : no model_cfg in this ckpt)"))

    # --- Episodes (from the training data, as in LeWAM)
    dataset = get_dataset(ROOT / eval_cfg.dataset_path, list(task_cfg.keys_to_cache))
    episodes, starts = sample_eval_episodes(dataset, eval_cfg.num_eval, cfg.seed, task_cfg.goal_offset_steps,
                                            eval_cfg.random_start, eval_cfg.min_episode_len)

    # --- World
    world = swm.World(**task_cfg.world, num_envs=eval_cfg.num_eval, image_shape=(224, 224),
                      max_episode_steps=2 * task_cfg.eval_budget) # 2x the budget, as in LeWAM

    # --- Policy
    # Resize only. LeWAM also applies ToDtype/Normalize, but this encoder takes uint8 and normalizes the frames itself.
    transform = {"pixels": transforms.Resize(eval_cfg.img_size), "goal": transforms.Resize(eval_cfg.img_size)}
    policy = LeWAMPolicy(model, s["action_mean"], s["action_std"], eval_cfg.inference_type,
                         h0=task_cfg.goal_offset_steps / stride, exec_actions=eval_cfg.exec_actions,
                         stride=stride, transform=transform, h_top=s.get("h_top"))
    world.set_policy(policy)

    # --- Evaluation
    if eval_cfg.get("out_dir"):
        results_path = ROOT / eval_cfg.out_dir # if out_dir is absolute, ROOT / out_dir = out_dir
    else:
        results_path = ROOT / "outputs" / "eval" / task_cfg.name / eval_cfg.inference_type
    results_path.mkdir(parents=True, exist_ok=True)

    print(f"[LOG]: Benchmark starts ------------ {task_cfg.name} | {eval_cfg.inference_type} | {eval_cfg.num_eval} episodes")
    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes,
        start_steps=starts,
        goal_offset=task_cfg.goal_offset_steps,
        eval_budget=task_cfg.eval_budget,
        callables=OmegaConf.to_container(task_cfg.callables, resolve=True),
        video=results_path if eval_cfg.video else None,
    )
    wall = time.time() - start_time
    print(f"[LOG]: success rate {metrics['success_rate']:.1f}% | {wall:.1f}s")

    # --- Save: append to results.txt, as in LeWAM
    with (results_path / "results.txt").open("a") as f:
        f.write("\n==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write(f"\n==== RESULTS ({eval_cfg.inference_type}) ====\nmetrics: {metrics}\ntime: {wall:.1f}s\n")

    # --- Save one row: result.json in out_dir and one line in summary_csv
    row = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "run": Path(cfg.data.ckpt_path).name,                 # checkpoints/<run>/
        "bench": eval_cfg.get("tag") or eval_cfg.inference_type,
        "success_rate": round(float(metrics["success_rate"]), 2),
        "data": Path(eval_cfg.dataset_path).stem,             # pusht125 / pusht200
        "ckpt": eval_cfg.ckpt,
        "epoch": s["epoch"],
        "Ks": " ".join(map(str, Ks)),
        "emb_dims": " ".join(map(str, model_cfg.emb_dims)),
        "inference_type": eval_cfg.inference_type,
        "goal_offset_steps": task_cfg.goal_offset_steps,
        "eval_budget": task_cfg.eval_budget,
        "exec_actions": eval_cfg.exec_actions,
        "random_start": eval_cfg.random_start,
        "num_eval": eval_cfg.num_eval,
        "seed": cfg.seed,
        "time_s": round(wall, 1),
    }
    to_list = lambda o: o.tolist() if hasattr(o, "tolist") else str(o) # JSON fallback for the numpy arrays of metrics (episode_successes, seeds)
    with (results_path / "result.json").open("w") as f:
        json.dump({**row, "metrics": metrics, "config": OmegaConf.to_container(cfg, resolve=True)}, f, indent=1, default=to_list)
    if eval_cfg.get("summary_csv"):
        summary = ROOT / eval_cfg.summary_csv
        summary.parent.mkdir(parents=True, exist_ok=True)
        new = not summary.exists() or summary.stat().st_size == 0
        with summary.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        try: # redraw <run>/plots/bench.png and <root>/plots/bench.png (scripts/plot.py)
            from scripts.plot import plot_benches
            plot_benches(summary)
        except Exception as e:
            print(f"[LOG]: plot failed ({e!r})")
    print(f"[LOG]: results in {results_path}")


if __name__ == "__main__":
    benchmark()
