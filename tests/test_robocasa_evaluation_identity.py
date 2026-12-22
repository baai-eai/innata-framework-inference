# SPDX-FileCopyrightText: Copyright (c) 2026, BAAI
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest

from cosmos_framework.inference.robocasa_sampling import (
    DMD2_ONE_STEP_SAMPLING,
    RELEASE_SAMPLING,
    policy_config_fingerprint,
)
from cosmos_framework.scripts import score_robocasa
from cosmos_framework.scripts.eval_robocasa import run_episode

CHECKPOINT = "/checkpoints/robocasa"
CHECKPOINT_HASH = "1" * 64
ATOMIC_CASE = {"case_id": "target50-001-00", "match": {"suite": "atomic_seen"}}
COMPOSITE_CASE = {"case_id": "target50-019-00", "match": {"suite": "composite_seen"}}
FP8_POLICY = {"quantization": {"method": "fp8"}, "compile": True}
POLICY_HASH = policy_config_fingerprint({**FP8_POLICY, "cuda_graphs": True})


def write_summary(directory, case, **policy):
    suite = case["match"]["suite"]
    row = {
        "case_id": case["case_id"],
        "suite": suite,
        "shift": 5.0 if suite == "atomic_seen" else 8.0,
        "checkpoint": CHECKPOINT,
        "weight_variant": "ema",
        "status": "completed",
        "success": True,
        "terminated": True,
        **policy,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(row))


@pytest.mark.parametrize("recorded_identity", [{"policy_config_sha256": POLICY_HASH}, {"cuda_graphs": True}])
def test_resume_accepts_matching_policy_identity(tmp_path, recorded_identity):
    write_summary(
        tmp_path,
        ATOMIC_CASE,
        sampling_mode=DMD2_ONE_STEP_SAMPLING,
        checkpoint_sha256=CHECKPOINT_HASH,
        policy_config=FP8_POLICY,
        **recorded_identity,
    )
    args = SimpleNamespace(
        checkpoint=CHECKPOINT,
        protocol="mixed-shift",
        sampling_mode=DMD2_ONE_STEP_SAMPLING,
        model_info={**FP8_POLICY, "policy_config_sha256": POLICY_HASH, "cuda_graphs": True},
    )
    run_episode(ATOMIC_CASE, tmp_path, None, None, args, checkpoint_sha256=CHECKPOINT_HASH)


@pytest.mark.parametrize("previous_hash", [None, "3" * 64])
def test_resume_rejects_unverified_cuda_graph_config(tmp_path, previous_hash):
    write_summary(
        tmp_path,
        ATOMIC_CASE,
        sampling_mode=DMD2_ONE_STEP_SAMPLING,
        checkpoint_sha256=CHECKPOINT_HASH,
        policy_config=FP8_POLICY,
        policy_config_sha256=previous_hash,
    )
    args = SimpleNamespace(
        checkpoint=CHECKPOINT,
        protocol="mixed-shift",
        sampling_mode=DMD2_ONE_STEP_SAMPLING,
        model_info={**FP8_POLICY, "policy_config_sha256": POLICY_HASH, "cuda_graphs": True},
    )
    with pytest.raises(ValueError, match="different inference configuration"):
        run_episode(ATOMIC_CASE, tmp_path, None, None, args, checkpoint_sha256=CHECKPOINT_HASH)


@pytest.fixture
def scoring_archives(tmp_path, monkeypatch):
    monkeypatch.setattr(score_robocasa, "SUITES", {"atomic_seen": 1, "composite_seen": 1})
    cases = {case["case_id"]: case for case in (ATOMIC_CASE, COMPOSITE_CASE)}
    return cases, tmp_path / "atomic", tmp_path / "composite"


def test_score_legacy_release_archives(scoring_archives):
    cases, atomic, composite = scoring_archives
    write_summary(atomic / ATOMIC_CASE["case_id"], ATOMIC_CASE)
    write_summary(composite / COMPOSITE_CASE["case_id"], COMPOSITE_CASE)
    scores = score_robocasa.case_results(cases, atomic, composite, {}, CHECKPOINT, "mixed-shift", False)
    assert scores["sampling_mode"] == RELEASE_SAMPLING
    assert scores["valid"] == 2


@pytest.mark.parametrize(
    ("second_policy", "error"),
    [
        ({"sampling_mode": RELEASE_SAMPLING}, "unexpected sampling mode"),
        ({"checkpoint_sha256": "4" * 64}, "different checkpoint fingerprint"),
        ({"policy_config_sha256": "3" * 64}, "different checkpoint fingerprint or inference configuration"),
    ],
)
def test_score_rejects_mixed_result_identity(scoring_archives, second_policy, error):
    cases, atomic, composite = scoring_archives
    policy = {
        "sampling_mode": DMD2_ONE_STEP_SAMPLING,
        "checkpoint_sha256": CHECKPOINT_HASH,
        "policy_config": FP8_POLICY,
        "policy_config_sha256": POLICY_HASH,
    }
    write_summary(atomic / ATOMIC_CASE["case_id"], ATOMIC_CASE, **policy)
    write_summary(composite / COMPOSITE_CASE["case_id"], COMPOSITE_CASE, **(policy | second_policy))
    with pytest.raises(ValueError, match=error):
        score_robocasa.case_results(cases, atomic, composite, {}, CHECKPOINT, "mixed-shift", False)


def test_score_accepts_pre_hash_quantized_receipts(scoring_archives):
    cases, atomic, composite = scoring_archives
    policy = {
        "sampling_mode": DMD2_ONE_STEP_SAMPLING,
        "checkpoint_sha256": CHECKPOINT_HASH,
        "policy_config": FP8_POLICY,
    }
    write_summary(atomic / ATOMIC_CASE["case_id"], ATOMIC_CASE, **policy)
    write_summary(composite / COMPOSITE_CASE["case_id"], COMPOSITE_CASE, **policy)
    scores = score_robocasa.case_results(
        cases, atomic, composite, {}, CHECKPOINT, "mixed-shift", False, sampling_mode=DMD2_ONE_STEP_SAMPLING
    )
    assert scores["valid"] == 2


def test_score_can_combine_complete_pre_hash_and_hashed_receipts(scoring_archives):
    cases, atomic, composite = scoring_archives
    policy = {
        "sampling_mode": DMD2_ONE_STEP_SAMPLING,
        "checkpoint_sha256": CHECKPOINT_HASH,
        "policy_config": FP8_POLICY,
        "cuda_graphs": True,
    }
    write_summary(atomic / ATOMIC_CASE["case_id"], ATOMIC_CASE, **policy)
    write_summary(composite / COMPOSITE_CASE["case_id"], COMPOSITE_CASE, **policy, policy_config_sha256=POLICY_HASH)
    scores = score_robocasa.case_results(cases, atomic, composite, {}, CHECKPOINT, "mixed-shift", False)
    assert scores["valid"] == 2
