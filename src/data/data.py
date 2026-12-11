"""Training dataset of LeWAM and leHWAM: frames from a .npy memmap, actions and episodes from the h5."""

import time
import torch
from torch.utils.data import Dataset, DataLoader
import h5py
import numpy as np
import hdf5plugin  # noqa: F401  registers the blosc filter of the h5 columns


def warm_page_cache(path, chunk=1 << 26):
    """Read the file once from start to end, to load it into the page cache of the OS.

    The random reads of the training then come from RAM, as with a full np.load. But all the processes that map
    the file share the same pages: 2 runs on 2 GPUs use 1 copy in RAM, not 2.
    If another run already loaded the file, this takes a few seconds.
    """
    t, buf, n = time.time(), bytearray(chunk), 0
    with open(path, "rb", buffering=0) as f:
        while (k := f.readinto(buf)):
            n += k
    print(f"[LOG]: {path} in the page cache ({n / 1e9:.1f} GB, {time.time() - t:.0f}s)", flush=True)


def held_out_episodes(ep_len, stride, eval_part, seed):
    """Draw the held-out episodes of the train/val split.

    Only the episodes with at least one sample (ep_len > stride) are drawn, in ep_offset order.
    DatasetLeHWAM.split_episodes (training) and scripts/benchmark.py (eval.episodes=val) both call this function.
    So the benchmark uses exactly the episodes that the training never saw.

    Returns:
        positions in ep_offset (= episode_idx of the h5) of the held-out episodes, eval_part of them (at least 1).
    """
    kept = np.nonzero(np.asarray(ep_len).reshape(-1) > stride)[0]
    n_eval = max(1, round(eval_part * len(kept)))
    perm = torch.randperm(len(kept), generator=torch.Generator().manual_seed(seed))[:n_eval]
    return kept[perm.numpy()]


class DatasetLeHWAM(Dataset):
    """One sample per start frame t of each episode. A chunk is K^0 steps (K^0 actions)."""

    def __init__(self, path_h5p, path_npy, stride, h_max=10, Ks=None):
        """
        Args:
            path_h5p: h5 of the dataset (episodes, actions).
            path_npy: uncompressed frames of the h5, (N, 3, H, W) uint8 (scripts/decompress_h5.py).
            stride: K^0, the number of steps between two LeWAM frames.
            h_max: maximum number of chunks from t to the LeWAM goal. If Ks has more than 1 level, K^1 / K^0
                replaces it.
            Ks: [K^0, ..., K^n], the step of each level. Gives hierarchical samples. None gives LeWAM samples.
        """
        if Ks is not None:
            Ks = [int(k) for k in Ks]
            assert Ks[0] == stride, "K^0 must be the LeWAM stride"
            assert all(a < b for a, b in zip(Ks, Ks[1:])), "Ks must be increasing"
            if len(Ks) > 1:
                assert Ks[1] % Ks[0] == 0, "K^1 must be a multiple of K^0 (the goal of level 0 is sampled in chunks)"
                h_max = Ks[1] // Ks[0] # t_g^0 = t + h*K^0, h in {1..K^1/K^0} -> t_g^0 in [t+K^0, t+K^1] -> h^0 = (t_g^0 - t) / K^1
        self.stride, self.h_max, self.Ks = stride, h_max, Ks
        # Map the frames, do not load them. All the runs on the machine share one copy in RAM (page cache).
        # If the frames do not fit in RAM, the training reads them from the disk (slower) and does not crash.
        warm_page_cache(path_npy)
        self.path_npy = path_npy
        self.frames = np.load(path_npy, mmap_mode="r") # (N, 3, H, W) uint8
        with h5py.File(path_h5p, "r") as f:
            ep_len = f["ep_len"][:].reshape(-1)
            ep_off = f["ep_offset"][:].reshape(-1)
            raw_act = torch.from_numpy(f["action"][:])
        self.ep_len, self.ep_off = ep_len, ep_off # for split_episodes
        self.h_top = int(ep_len.max()) # normalizes the top-level h (its goal is random in [t+K^n, end of the episode])
        no_nan = raw_act[~torch.isnan(raw_act).any(1)]
        mean, std = no_nan.mean(0), no_nan.std(0)
        std[std == 0] = 1.0
        self.mean, self.std = mean.tolist(), std.tolist()
        self.actions = ((raw_act.float() - torch.tensor(self.mean)) / torch.tensor(self.std)).half()

        # Valid starts: t in [0, ep_len - K^0) of each episode
        frame_starts, ep_starts, frames_to_terminal = [], [], []
        for o, n in zip(ep_off, ep_len):
            t = np.arange(max(0, n - stride))
            frame_starts.append(o + t)
            ep_starts.append(np.full(t.size, o))
            frames_to_terminal.append(n - 1 - t)
        self.frame_starts, self.ep_starts, self.frames_to_terminal = (
            torch.from_numpy(np.concatenate(a).astype(np.int64)) for a in (frame_starts, ep_starts, frames_to_terminal))

    def __len__(self):
        return self.frame_starts.numel()

    def __getstate__(self):
        """DataLoader workers started with spawn (macOS) get a pickled dataset. Drop the memmap, so that
        __setstate__ opens it again and the frames are not copied."""
        state = self.__dict__.copy()
        state["frames"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.frames = np.load(self.path_npy, mmap_mode="r")

    def split_episodes(self, eval_part, seed):
        """Split the samples into train and eval by whole episodes.

        LeWAM splits random frames. Each eval frame then has neighbors 1 step away in the training set, so the
        eval loss is in effect a training loss and cannot show overfitting.

        The episodes come from held_out_episodes, as in scripts/benchmark.py (eval.episodes=val).

        Returns:
            train_idx, eval_idx: sample indices. eval_idx covers eval_part of the episodes (at least 1 episode).
        """
        eval_eps = torch.from_numpy(self.ep_off[held_out_episodes(self.ep_len, self.stride, eval_part, seed)].astype(np.int64))
        is_eval = torch.isin(self.ep_starts, eval_eps)
        return (~is_eval).nonzero()[:, 0].tolist(), is_eval.nonzero()[:, 0].tolist()

    def __getitem__(self, i):
        """
        Returns:
            Ks is None: o_history, o_target, o_goal, o_actions, actions_valid, h_norm, history_pad.
            Ks given: frames, o_actions, actions_valid, hs, history_pad, with:
                frames: (4+2n, 3, H, W), [t-K^0, t, (t+K^i, goal^i) for i = 0..n].
                    t+K^i is at index 2+2i, goal^i at index 3+2i.
                    For the top level, goal^n = t_g^n is in [t+K^n, end of the episode].
                hs: (n+1,), the h^i of each level.
        """
        t, ep_start = int(self.frame_starts[i]), int(self.ep_starts[i])
        ftt = int(self.frames_to_terminal[i]) # number of frames to the end of the episode
        pad = t - self.stride < ep_start
        t_prev = t if pad else t - self.stride
        history_pad = torch.tensor([pad, False])
        h = min(int(torch.randint(1, self.h_max + 1, (1,))), max(1, ftt // self.stride))

        n_act = 2 * self.stride
        n_valid = min(n_act, ftt)
        actions = torch.zeros(n_act, self.actions.shape[1])
        actions[:n_valid] = self.actions[t:t + n_valid].float()
        action_valid = torch.zeros(n_act)
        action_valid[:n_valid] = 1

        # Level 0: same as LeWAM
        idx = [t_prev, t, t + self.stride, t + h * self.stride]

        if self.Ks is None:
            frames = torch.from_numpy(self.frames[idx]) # fancy indexing of the memmap makes a copy in RAM
            return frames[:2], frames[2:3], frames[3:4], actions, action_valid, torch.tensor(h / self.h_max), history_pad

        # Levels i >= 1: each frame is clamped to the end of the episode
        hs = [h / self.h_max]
        n = len(self.Ks) - 1
        for k in range(1, n + 1):
            K = self.Ks[k]
            if k < n: # t_g^k in [t+K^k, t+K^{k+1}]
                # closed interval: at inference, the last replan before the level above refreshes is at distance K^k
                d = min(int(torch.randint(K, self.Ks[k + 1] + 1, (1,))), ftt)
                hs.append(d / self.Ks[k + 1])
            else:   # top level: t_g^n in [t+K^n, end] (hindsight goal). t_g^n = end if the episode ends before t+K^n
                d = int(torch.randint(min(K, ftt), ftt + 1, (1,)))
                hs.append(d / self.h_top)
            idx += [t + min(K, ftt), t + d]

        frames = torch.from_numpy(self.frames[idx])
        return frames, actions, action_valid, torch.tensor(hs, dtype=torch.float32), history_pad
