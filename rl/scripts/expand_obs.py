#!/usr/bin/env python3
"""Add inputs at the end of the policy observation of an rsl-rl checkpoint, so that a policy
trained without them continues in a task that has them (the flat from-scratch policy, 325
inputs, in the stair task, 325 + 405 front-map inputs).

The new inputs get zero weights in the first actor layer, mean 0 and std 1 in the observation
normaliser, and zero Adam moments, so the policy's output is unchanged until training moves the
new weights. The critic is not touched. Optionally also sets the action noise std.

  ./rospider rl rl/scripts/expand_obs.py IN.pt OUT.pt 405 [noise std]
"""
import sys

import torch

src, dst, add = sys.argv[1], sys.argv[2], int(sys.argv[3])
std = float(sys.argv[4]) if len(sys.argv) > 4 else None
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
old = sd["actor.0.weight"].shape[1]


def pad(t: torch.Tensor, value: float) -> torch.Tensor:
    return torch.cat([t, torch.full((*t.shape[:-1], add), value, dtype=t.dtype)], dim=-1)


for k in list(sd):
    if k == "actor.0.weight" or (k.startswith("actor_obs_normalizer.") and sd[k].ndim >= 1 and sd[k].shape[-1] == old):
        fill = 1.0 if k.endswith(("_var", "_std")) else 0.0
        sd[k] = pad(sd[k], fill)
        print(f"{k}: {old} -> {sd[k].shape[-1]} (new entries {fill})")
n = 0
for st in ck.get("optimizer_state_dict", {}).get("state", {}).values():
    for k, v in st.items():
        if torch.is_tensor(v) and v.ndim == 2 and v.shape[-1] == old and v.shape[0] == sd["actor.0.weight"].shape[0]:
            st[k] = pad(v, 0.0); n += 1
print(f"optimizer moments padded: {n}")
if std is not None:
    if "std" in sd:
        sd["std"] = torch.full_like(sd["std"], std)
    else:
        sd["log_std"] = torch.full_like(sd["log_std"], float(torch.log(torch.tensor(std))))
    print(f"noise std -> {std}")
torch.save(ck, dst)
print(f"saved {dst}")
