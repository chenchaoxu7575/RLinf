# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared rollout-side bucket receiving, IPC unpacking, and weight validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from rlinf.scheduler import Worker


def _extract_scalar_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"Expected a single-element tensor for {field_name}, "
                f"got shape {tuple(value.shape)}."
            )
        return int(value.item())
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Expected an integer for {field_name}, got {type(value).__name__}: {value!r}."
        )
    return value


def receive_hf_weights(
    worker: Worker,
    actor_group_name: str,
    actor_rank: int,
    load_bucket: Callable[[dict[str, Any]], None],
    *,
    on_first_bucket: Callable[[], None] | None = None,
) -> int | None:
    """Receive named actor weight buckets and load them in order.

    Prefetches the next bucket asynchronously while loading the current one.
    If loading or ``on_first_bucket`` raises, remaining buckets are still
    drained before re-raising so the sender does not deadlock on subsequent
    ``send()`` calls.

    Args:
        worker: Local RLinf worker bound to the receiving rollout rank.
        actor_group_name: Source actor worker group name.
        actor_rank: Source actor rank assigned to this rollout rank.
        load_bucket: Callback invoked with each received bucket dict (after
            header keys ``bucket_length`` and ``weight_version`` are popped).
        on_first_bucket: Optional hook run once after bucket 0 arrives and
            before loading begins (e.g., to wake offloaded weights).

    Returns:
        The policy weight version supplied by the actor, or ``None`` if omitted.
    """
    # Phase 1: receive header bucket and parse bucket count / optional version.
    bucket = worker.recv(src_group_name=actor_group_name, src_rank=actor_rank)
    count = _extract_scalar_int(
        bucket.pop("bucket_length", 1), field_name="bucket_length"
    )
    raw_version = bucket.pop("weight_version", None)
    version = (
        _extract_scalar_int(raw_version, field_name="weight_version")
        if raw_version is not None
        else None
    )
    if count < 1:
        raise ValueError(f"Expected positive weight bucket count, got {count}.")

    first_error: Exception | None = None
    if on_first_bucket is not None:
        try:
            on_first_bucket()
        except Exception as exc:
            first_error = exc

    # Phase 2: double-buffer prefetch next bucket while loading current bucket;
    # always drain remaining buckets on error to keep the sender unblocked.
    for index in range(count):
        pending = (
            worker.recv(
                src_group_name=actor_group_name, src_rank=actor_rank, async_op=True
            )
            if index + 1 < count
            else None
        )
        if first_error is None:
            try:
                load_bucket(bucket)
            except Exception as exc:
                first_error = exc
        bucket = pending.wait() if pending is not None else None

    if first_error is not None:
        raise first_error
    return version


def unpack_collocated_bucket(
    bucket: Mapping[str, Any],
    device_index: int,
    rename: Callable[[str], str] | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """Rebuild collocated weight handles onto the receiving process's ``device_index``.

    Remaps the device slot in each handle tuple to ``device_index`` so
    processes with different visible-device masks open the tensor on their
    local accelerator index.

    Args:
        bucket: Mapping of parameter names to ``(rebuild_fn, args)`` tuples
            produced by ``torch.multiprocessing.reductions.reduce_tensor``.
        device_index: Local accelerator index in the receiving process.
        rename: Optional parameter-name transform applied to each key.

    Returns:
        List of ``(name, tensor)`` pairs ready for ``model.load_weights(...)``.
    """
    unpacked: list[tuple[str, torch.Tensor]] = []
    for name, handle in bucket.items():
        func, args = handle
        list_args = list(args)
        # Slot 6 is the device index argument of PyTorch's rebuild_cuda_tensor.
        list_args[6] = device_index
        tensor = func(*list_args)
        mapped_name = rename(name) if rename is not None else name
        unpacked.append((mapped_name, tensor))
    return unpacked


def _posi_norm(tensor: torch.Tensor) -> torch.Tensor:
    """Compute a position-sensitive norm to detect misaligned weight loads."""
    posi_tensor = (
        torch.arange(tensor.numel(), dtype=tensor.dtype, device=tensor.device).view_as(
            tensor
        )
        / tensor.numel()
        - 0.5
    )
    return (tensor - posi_tensor).norm()


def validate_weight_init(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot per-parameter position-sensitive norms before the first sync."""
    weight_norm_dict = {
        key: _posi_norm(value) for key, value in model.state_dict().items()
    }
    # Synchronize before returning so async norm kernels finish before buffers free.
    Worker.torch_platform.synchronize()
    return weight_norm_dict


def validate_weight_diff(
    model: torch.nn.Module, weight_norm_dict: Mapping[str, torch.Tensor]
) -> list[str]:
    """Return parameter names whose post-sync position norm diverges from baseline."""
    diff_keys: list[str] = []
    for name, value in model.state_dict().items():
        synced_norm = _posi_norm(value)
        if not torch.allclose(
            synced_norm,
            weight_norm_dict[name],
            rtol=1e-3,
            atol=1e-4,
        ):
            diff_keys.append(name)
    return diff_keys
