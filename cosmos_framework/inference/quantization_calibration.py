"""Collect per-input-channel activation maxima for SmoothQuant."""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.utils.generator.quantization import _get_filter_fn


class ActivationCalibration:
    def __init__(self, model: torch.nn.Module, config: QuantizationConfig, output: Path):
        self.output = output
        self.requests = 0
        self.maxima: dict[str, torch.Tensor] = {}
        self.bucket_maxima: dict[str, dict[str, torch.Tensor]] = {}
        self.step_counts: Counter[str] = Counter()
        self.branch_steps: Counter[str] = Counter()
        self.bucket: str | None = None
        self.handles = []
        selected = _get_filter_fn(config)
        for name, module in model.named_modules():
            if selected(module, name):
                canonical = ".".join(part for part in name.split(".") if part != "_orig_mod")
                self.handles.append(module.register_forward_pre_hook(self._observer(canonical)))
        if not self.handles:
            raise ValueError("No Linear modules matched calibration selection")

    def _observer(self, name: str):
        def observe(module, args):
            value = args[0].detach()
            if value.numel() == 0:
                return
            maximum = value.reshape(-1, value.shape[-1]).abs().amax(dim=0).float()
            if self.bucket is not None:
                group = self.bucket_maxima.setdefault(self.bucket, {})
                previous = group.get(name)
                group[name] = maximum if previous is None else torch.maximum(previous, maximum)
            previous = self.maxima.get(name)
            self.maxima[name] = maximum if previous is None else torch.maximum(previous, maximum)

        return observe

    @contextmanager
    def observe_step(self, branch: str, num_steps: int):
        index = self.branch_steps[branch]
        self.branch_steps[branch] += 1
        self.step_counts[f"{branch}:{index}"] += 1
        previous = self.bucket
        self.bucket = f"{branch}:{min(2, index * 3 // num_steps)}"
        try:
            yield
        finally:
            self.bucket = previous

    def finish_request(self, save_every: int = 1):
        self.requests += 1
        self.branch_steps.clear()
        if self.requests % save_every:
            return
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output.with_suffix(self.output.suffix + ".tmp")
        temporary.write_text(
            json.dumps({
                "requests": self.requests,
                "step_counts": dict(sorted(self.step_counts.items())),
                "activation_amax_by_branch_and_phase": {
                    bucket: {name: value.cpu().tolist() for name, value in sorted(maxima.items())}
                    for bucket, maxima in sorted(self.bucket_maxima.items())
                },
                "activation_amax": {key: value.cpu().tolist() for key, value in sorted(self.maxima.items())},
            }, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.output)
