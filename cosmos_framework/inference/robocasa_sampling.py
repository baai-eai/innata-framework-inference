# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

"""Sampling identities shared by RoboCasa release serving and evaluation."""

import hashlib
import json
from pathlib import Path

RELEASE_SAMPLING = "release"
DMD2_SAMPLING = "dmd2-euler-1v2a"
DMD2_ONE_STEP_SAMPLING = "dmd2-euler-1v1a"
DMD2_VIDEO_STEPS = 1
DMD2_ACTION_STEPS = 2
DMD2_GUIDANCE = 1.0
DMD2_STEP_COUNTS = {
    DMD2_SAMPLING: (DMD2_VIDEO_STEPS, DMD2_ACTION_STEPS),
    DMD2_ONE_STEP_SAMPLING: (1, 1),
}
SAMPLING_MODES = (RELEASE_SAMPLING, *DMD2_STEP_COUNTS)


def policy_config_fingerprint(policy_config: dict) -> str:
    """Hash the serialized inference settings used by the policy server."""
    return hashlib.sha256(json.dumps(policy_config, sort_keys=True).encode()).hexdigest()


def checkpoint_fingerprint(checkpoint: Path) -> str:
    """Hash the HF config, checkpoint index, and every indexed weight shard."""
    index = checkpoint / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    if not shards or any(Path(shard).name != shard for shard in shards):
        raise ValueError("Expected checkpoint-local safetensors shard names")
    digest = hashlib.sha256()
    for name in ("config.json", index.name, *shards):
        with (checkpoint / name).open("rb") as source:
            digest.update(name.encode() + b"\0" + hashlib.file_digest(source, "sha256").digest())
    return digest.hexdigest()
