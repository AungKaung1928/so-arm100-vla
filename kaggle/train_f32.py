"""lerobot-train for SmolVLA with the trained weights in float32 and the frozen VLM in VLM_DTYPE.

    VLM_DTYPE=float16 python train_f32.py --policy.path=lerobot/smolvla_base ...   # lerobot-train flags

LeRobot 0.6.1 loads the action expert in bfloat16 and AdamW updates it in place. A step of about
the learning rate (1e-4) is below half the bfloat16 spacing of a weight of 0.03125 or more, so it can
round to nothing: after the first T4 run 45 % of the expert's bfloat16 weights equalled the base
checkpoint, against 5 % of its few float32 layers at the same resolution. The frozen VLM gets no updates, so half precision is fine there, and a T4
has float16 hardware but none for bfloat16.
"""
import os

import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts import lerobot_train

_from_pretrained = SmolVLAPolicy.from_pretrained.__func__


def set_dtypes(policy, frozen):
    for p in policy.parameters():
        p.data = p.data.to(torch.float32 if p.requires_grad else frozen)
    policy.model.vlm_with_expert.lm_expert.to(torch.float32)
    return policy


def from_pretrained(cls, *args, **kwargs):
    policy = set_dtypes(_from_pretrained(cls, *args, **kwargs), getattr(torch, os.environ["VLM_DTYPE"]))
    sizes = {}
    for p in policy.parameters():
        key = f"{'trained' if p.requires_grad else 'frozen'} {str(p.dtype)[6:]}"
        sizes[key] = sizes.get(key, 0) + p.numel()
    print("train_f32:", {k: f"{n / 1e6:.0f}M" for k, n in sizes.items()}, flush=True)
    return policy


if __name__ == "__main__":
    SmolVLAPolicy.from_pretrained = classmethod(from_pretrained)
    lerobot_train.main()
