# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

"""Euler sampling for rectified-flow models with joint vision and action predictions."""

import math
from collections.abc import Callable

import torch

JointEulerSchedule = tuple[tuple[float, ...], tuple[float, ...]]


def joint_euler_schedule(
    video_steps: int, action_steps: int, *, video_shift: float, action_shift: float
) -> JointEulerSchedule:
    """Return the aligned video and action sigmas, including the final zero.

    Shorter streams hold their last nonzero sigma until the last joint prediction.
    This matches DMD2 random-exit training when it exits at that prediction.
    """
    if video_steps < 1 or action_steps < 1:
        raise ValueError("Each Euler stream needs at least one denoising step")
    if any(not math.isfinite(shift) or shift <= 0 for shift in (video_shift, action_shift)):
        raise ValueError("Euler shifts must be finite and positive")

    joint_steps = max(video_steps, action_steps)

    def stream(steps: int, shift: float) -> tuple[float, ...]:
        times = (1.0 - i / steps for i in range(steps))
        sigmas = tuple(shift * t / (1.0 + (shift - 1.0) * t) for t in times)
        return (*sigmas, *(sigmas[-1],) * (joint_steps - steps), 0.0)

    return stream(video_steps, video_shift), stream(action_steps, action_shift)


def sample_joint_euler(
    velocity_fn: Callable[[list[torch.Tensor], torch.Tensor, torch.Tensor], list[torch.Tensor]],
    initial_noise: list[torch.Tensor],
    video_sizes: list[int],
    condition_reference: list[torch.Tensor],
    condition_mask: list[torch.Tensor],
    schedule: JointEulerSchedule,
    num_train_timesteps: int,
) -> list[torch.Tensor]:
    """Denoise flat video/action pairs with independent model timesteps."""
    video_sigmas, action_sigmas = schedule
    device = initial_noise[0].device
    latents = initial_noise
    pinned = [mask.to(dtype=torch.bool) for mask in condition_mask]
    for video_sigma, action_sigma, video_next, action_next in zip(
        video_sigmas[:-1], action_sigmas[:-1], video_sigmas[1:], action_sigmas[1:], strict=True
    ):
        video_timestep = torch.tensor([[video_sigma * num_train_timesteps]], device=device, dtype=torch.float32)
        action_timestep = torch.tensor([[action_sigma * num_train_timesteps]], device=device, dtype=torch.float32)
        velocities = velocity_fn(latents, video_timestep, action_timestep)
        updated = []
        for x, v, size, clean, mask in zip(latents, velocities, video_sizes, condition_reference, pinned, strict=True):
            video = x[:size]
            if video_next != video_sigma:
                video = video + (video_next - video_sigma) * v[:size].float()
            action = x[size:]
            if action_next != action_sigma:
                action = action + (action_next - action_sigma) * v[size:].float()
            updated.append(torch.where(mask, clean, torch.cat((video, action))))
        latents = updated
    return latents
