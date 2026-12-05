"""stable_worldmodel policy that plans with a leHWAM (or leWAM) model."""

import numpy as np
import torch
from collections import deque
from stable_worldmodel.policy import BasePolicy


# ------------------------------------------------ Utils ------------------------------------------------


def last_frame(x):
    """Keep the last frame: (n_envs, T, 3, H, W) -> (n_envs, 3, H, W). The world can give a history of T frames."""
    return x[:, -1] if x.ndim == 5 else x


# ------------------------------------------------ Policy ------------------------------------------------


class LeWAMPolicy(BasePolicy):
    """stable_worldmodel policy around model.generate. Does the job of LeWAMPolicy + LeWAMPlanner in LeWAM.

    For each env, the policy keeps:
        - the frames of the last stride steps, to build the history (t - stride, t) as in data.py
        - the actions left to execute before the next replan
        - the number of chunks left to reach the goal (gives h_norm)
        - the sub-goals of each level (persistent_direct_policy only, see leHWAM.empty_subgoals)
    """

    def __init__(self, model, action_mean, action_std, inference_type, h0, exec_actions=5, stride=5, transform=None, h_top=None):
        """
        Args:
            model: leHWAM (or leWAM), already on its device.
            action_mean: (act_dim,) action mean that train.py saves in the ckpt, to un-normalize the actions.
            action_std: (act_dim,) action std, same source.
            inference_type: "direct_policy" | "persistent_direct_policy" | "best-of-K" | "gradient_based".
            h0: number of chunks to the goal at the start (goal_offset_steps / stride).
            exec_actions: number of actions to execute before the next replan.
            stride: K^0 (ckpt["Ks"][0]).
            transform: {info key: transform}, applied by BasePolicy._prepare_info.
            h_top: ckpt["h_top"], normalizes the top-level h (hierarchical model only).
        """
        super().__init__()
        self.type = inference_type
        self.model = model.eval()
        self.lewam = getattr(model, "lewam", model) # leHWAM: its LeWAM. leWAM: the model itself.
        self.device = next(model.parameters()).device
        self.mean = torch.tensor(action_mean, dtype=torch.float32)
        self.std = torch.tensor(action_std, dtype=torch.float32)
        self.inference_type = inference_type
        self.h0 = float(h0)
        self.exec_actions = exec_actions
        self.stride = stride
        self.h_max = self.lewam.h_max # same h_max as the training (K^1 / K^0, or 10 for LeWAM alone)
        self.transform = transform or {}

        # Hierarchical if the ckpt has levels above LeWAM. An old leWAM ckpt has Ks = [5] and untrained hlayers.
        self.Ks = list(getattr(model, "Ks", [stride]))
        self.hier = len(self.Ks) > 1
        self.h_top = h_top
        if self.hier:
            assert len(model.hlayers) == len(self.Ks) - 1, "one hlayer per level above LeWAM"
            assert h_top is not None, "the hierarchical inference needs ckpt['h_top']"
            assert inference_type in ("direct_policy", "persistent_direct_policy", "best-of-K", "gradient_based"), \
                f"{inference_type} not implemented for the hierarchical inference"

        assert exec_actions > 0, "need at least 1 action per replan"
        # direct_policy gives only the first chunk (5 actions). The planners give n_steps * 5 actions.
        assert inference_type not in ("direct_policy", "persistent_direct_policy") or exec_actions <= 5, \
            "direct_policy only gives 5 actions"

    def set_env(self, env):
        """Called by world.set_policy. Create the state of each env."""
        self.env = env
        n = env.num_envs
        self.buffers = [deque() for _ in range(n)]      # actions to execute
        self.frames = [{} for _ in range(n)]            # {step: (3, H, W)} for the last stride steps
        self.steps = np.zeros(n, dtype=np.int64)        # steps since the start of the episode
        self.chunks_left = np.full(n, self.h0)          # chunks to reach the goal
        persistent = self.hier and self.inference_type == "persistent_direct_policy"
        self.subgoals = self.model.empty_subgoals(n, self.device) if persistent else None # sub-goals kept between replans

    def _flush(self, i):
        """Clear the state of env i after the world resets it."""
        self.buffers[i].clear()
        self.frames[i].clear()
        self.steps[i] = 0
        self.chunks_left[i] = self.h0
        if self.subgoals is not None:
            self.subgoals["top"][i] = -1 # no sub-goal kept: the next replan samples all the sub-goals again

    # ------------------------------- Get action -------------------------------

    @torch.no_grad()
    def get_action(self, info_dict, **kwargs):
        """Return one action per env. The world calls this method at every step.

        Args:
            info_dict: info_dict["pixels"] and info_dict["goal"] are (n_envs, T, H, W, 3) uint8.

        Returns:
            (n_envs, act_dim) actions.
        """
        n = self.env.num_envs

        # The world sets _needs_flush only with reset_mode="auto" (not in the dataset eval).
        # Pop the key, else the envs are flushed at every step.
        flush = info_dict.pop("_needs_flush", None)
        if flush is not None:
            for i in np.nonzero(np.asarray(flush, dtype=bool).reshape(n, -1)[:, -1])[0]:
                self._flush(i)

        info = self._prepare_info(info_dict) # pixels, goal -> (n_envs, T, 3, H, W), still uint8 (see transform)

        # With reset_mode="wait", the world does not step the finished envs
        dead = np.asarray(info.get("terminated", np.zeros(n)), dtype=bool).reshape(n, -1)[:, -1]
        alive = [i for i in range(n) if not dead[i]]
        replan = [i for i in alive if len(self.buffers[i]) == 0]

        # --- Store the current frame of each env
        pixels = last_frame(info["pixels"])                                           # (n_envs, 3, H, W)
        for i in alive:
            s = int(self.steps[i])
            self.frames[i][s] = pixels[i].clone()
            self.frames[i] = {k: f for k, f in self.frames[i].items() if k >= s - self.stride}

        # --- Plan new actions for the envs with an empty buffer
        if replan:
            a = self._plan(info, replan)[:, :self.exec_actions]                       # (R, exec_actions, act_dim)
            a = a.float().cpu() * self.std + self.mean                                # un-normalize, as in data.py
            for r, i in enumerate(replan):
                self.buffers[i].extend(a[r])
                self.chunks_left[i] = max(self.chunks_left[i] - a.shape[1] / self.stride, 1.0) # as in LeWAM
            if self.subgoals is not None: # the kept sub-goals get closer as the actions execute
                self.subgoals["dist"][replan] -= a.shape[1]

        # --- One action per env
        action = torch.full((n, self.mean.shape[0]), float("nan"))                    # NaN: the world does not step dead envs
        for i in alive:
            action[i] = self.buffers[i].popleft()
            self.steps[i] += 1
        return action.reshape(*self.env.action_space.shape).numpy()

    def _plan(self, info, replan):
        """Build the inputs of model.generate for the R envs in replan, and call it.

        Returns:
            (R, n_actions, act_dim) normalized actions.
        """
        R = len(replan)
        o_history = []
        history_pad = torch.zeros(R, 2, dtype=torch.bool)
        for r, i in enumerate(replan):
            s = int(self.steps[i])
            pad = s < self.stride                       # no frame at t - stride at the start of the episode
            t_prev = s if pad else s - self.stride      # as in data.py
            history_pad[r, 0] = pad
            o_history.append(torch.stack([self.frames[i][t_prev], self.frames[i][s]]))

        o_history = torch.stack(o_history).to(self.device)                            # (R, 2, 3, H, W)
        o_goal = last_frame(info["goal"])[replan].unsqueeze(1).to(self.device)        # (R, 1, 3, H, W)
        history_pad = history_pad.to(self.device)

        if not self.hier: # LeWAM alone (persistent_direct_policy = direct_policy with no levels above)
            h_norm = np.minimum(self.chunks_left[replan], self.h_max) / self.h_max    # chunks left / h_max, as in data.py
            h_norm = torch.tensor(h_norm, dtype=torch.float32, device=self.device)    # (R,)
            t = "direct_policy" if self.inference_type == "persistent_direct_policy" else self.inference_type
            return self.lewam.generate(o_history, o_goal, h_norm, history_pad, t)

        d = [max(self.h0 * self.stride - self.steps[i], self.stride) for i in replan]
        d = torch.tensor(d, dtype=torch.float32, device=self.device)                  # (R,) steps to the goal
        # h of each level, as in data.py: d / K^{k+1} for k < n, d / h_top for the top level. Only the top-level h is used.
        norm = torch.tensor(self.Ks[1:] + [self.h_top], dtype=torch.float32, device=self.device)
        hs = (d[:, None] / norm).clamp(max=1.0)                                       # (R, n+1)

        if self.subgoals is None:
            return self.model.generate(o_history, o_goal, hs, d, history_pad, self.inference_type,
                                       n_predicted_steps=self.exec_actions)

        # Take the sub-goals of the R envs, let generate update them in place, then write them back for all the envs
        idx = torch.tensor(replan, device=self.device)
        sub = {"z": [z[idx] for z in self.subgoals["z"]], "dist": self.subgoals["dist"][idx], "top": self.subgoals["top"][idx]}
        x = self.model.generate(o_history, o_goal, hs, d, history_pad, self.inference_type, subgoals=sub,
                                n_predicted_steps=self.exec_actions)
        for z, z_sub in zip(self.subgoals["z"], sub["z"]):
            z[idx] = z_sub
        self.subgoals["dist"][idx] = sub["dist"]
        self.subgoals["top"][idx] = sub["top"]
        return x
