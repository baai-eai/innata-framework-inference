# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from cosmos_framework.model.generator.diffusion.samplers.joint_euler import joint_euler_schedule, sample_joint_euler


@pytest.mark.parametrize("video_shift", [5.0, 8.0])
def test_1v1a_runs_one_joint_forward_and_keeps_conditions(video_shift):
    schedule = joint_euler_schedule(1, 1, video_shift=video_shift, action_shift=3.0)
    assert schedule == ((1.0, 0.0), (1.0, 0.0))
    noise = torch.tensor([4.0, 3.0, 9.0, 7.0])
    reference = torch.tensor([4.0, 0.0, 9.0, 0.0])
    mask = torch.tensor([True, False, True, False])
    calls = []

    def velocity(latents, video_timestep, action_timestep):
        torch.testing.assert_close(latents[0], noise)
        calls.append((video_timestep.item(), action_timestep.item()))
        return [torch.tensor([2.0, 1.0, 6.0, 4.0])]

    result = sample_joint_euler(velocity, [noise], [2], [reference], [mask], schedule, 1000)
    assert calls == [(1000.0, 1000.0)]
    torch.testing.assert_close(result[0], torch.tensor([4.0, 2.0, 9.0, 3.0]))
