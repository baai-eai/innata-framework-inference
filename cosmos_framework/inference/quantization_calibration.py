"""Collect activation statistics for SmoothQuant and AWQ."""

from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from random import Random

import torch

from cosmos_framework.configs.base.defaults.quantization import QuantizationConfig
from cosmos_framework.utils.generator.quantization import _get_filter_fn


class _AWQActivationRows:
    """Track channel means and retain a bounded sample of rows across requests."""

    def __init__(self, rows_per_module: int = 64):
        self.rows_per_module = rows_per_module
        self.samples: dict[str, torch.Tensor] = {}
        self.sums: dict[str, torch.Tensor] = {}
        self.tokens: Counter[str] = Counter()
        self.candidates: Counter[str] = Counter()
        self.random = Random(42)

    def observe(self, name: str, values: torch.Tensor, absolute: torch.Tensor) -> None:
        count, channels = values.shape
        total = absolute.sum(dim=0, dtype=torch.float32)
        if name in self.samples:
            self.sums[name].add_(total)
        else:
            self.sums[name] = total
            self.samples[name] = values.new_empty((self.rows_per_module, channels))
        self.tokens[name] += count
        # Sample two strata from long streams so a large video batch does not
        # consume the reservoir, while short Action/Understanding streams contribute too.
        split = max(1, count // 2)
        for start, end in ((0, split), (split, count)):
            if start == end:
                continue
            seen = self.candidates[name]
            index = seen if seen < self.rows_per_module else self.random.randrange(seen + 1)
            if index < self.rows_per_module:
                self.samples[name][index].copy_(values[self.random.randrange(start, end)])
            self.candidates[name] += 1

    def snapshot(self) -> dict:
        return {
            "activation_abs_mean": {name: total.cpu() / self.tokens[name] for name, total in self.sums.items()},
            "activation_rows": {
                name: rows[: min(self.rows_per_module, self.candidates[name])].cpu()
                for name, rows in self.samples.items()
            },
            "activation_tokens": dict(self.tokens),
        }


class ActivationCalibration:
    def __init__(
        self,
        model: torch.nn.Module,
        config: QuantizationConfig,
        output: Path,
        awq_output: Path | None = None,
        awq_provenance: dict | None = None,
    ):
        self.output = output
        self.awq_output = awq_output
        self.awq_rows = _AWQActivationRows() if awq_output is not None else None
        self.awq_provenance = awq_provenance or {}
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
            rows = value.reshape(-1, value.shape[-1])
            absolute = rows.abs()
            maximum = absolute.amax(dim=0).float()
            if self.awq_rows is not None:
                self.awq_rows.observe(name, rows, absolute)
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
        if self.awq_rows is not None:
            assert self.awq_output is not None
            self.awq_output.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.awq_output.with_suffix(self.awq_output.suffix + ".tmp")
            torch.save(
                {
                    "version": 1,
                    "requests": self.requests,
                    "provenance": self.awq_provenance,
                    **self.awq_rows.snapshot(),
                },
                temporary,
            )
            temporary.replace(self.awq_output)
