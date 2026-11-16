#!/usr/bin/env python3
"""Set the action noise std stored in an rsl-rl checkpoint (exploration restart).

The v2 flat stage ends with std 0.02 (from 0.50): the gait reward is a product of
exp terms that punishes any timing noise, so PPO drives the std down. A stage that
must discover a new motion (56 mm risers) needs exploration back.

  ./rospider rl rl/scripts/set_noise.py IN.pt OUT.pt 0.3
"""
import sys

import torch

src, dst, std = sys.argv[1], sys.argv[2], float(sys.argv[3])
ck = torch.load(src, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
if "std" in sd:
    old = sd["std"].mean().item(); sd["std"] = torch.full_like(sd["std"], std)
else:
    old = sd["log_std"].exp().mean().item(); sd["log_std"] = torch.full_like(sd["log_std"], float(torch.log(torch.tensor(std))))
# optimizer state is kept: rsl-rl resume loads it unconditionally
torch.save(ck, dst)
print(f"noise std {old:.3f} -> {std:.3f}: {dst}")
