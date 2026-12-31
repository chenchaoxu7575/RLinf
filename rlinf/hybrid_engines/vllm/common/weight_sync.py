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

"""Native vLLM weight-sync plugin backed by RLinf's adaptive transport."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.config.weight_transfer import WeightTransferConfig

    from rlinf.scheduler import WorkerAddress

try:
    from vllm.distributed.weight_transfer.base import (
        WeightTransferEngine as _WeightTransferEngineBase,
    )
    from vllm.distributed.weight_transfer.base import (
        WeightTransferInitInfo as _WeightTransferInitInfoBase,
    )
    from vllm.distributed.weight_transfer.base import (
        WeightTransferUpdateInfo as _WeightTransferUpdateInfoBase,
    )
except ImportError:
    # Older vLLM releases (e.g. 0.8.5 in package-build CI) and vLLM-free
    # environments still import this module during package discovery or plugin
    # scanning; degrade cleanly until vLLM >= 0.34 provides weight_transfer.
    _WeightTransferEngineBase = object  # type: ignore[assignment,misc]
    _WeightTransferInitInfoBase = object  # type: ignore[assignment,misc]
    _WeightTransferUpdateInfoBase = object  # type: ignore[assignment,misc]


class _ChildSyncWorker(Protocol):
    """Minimal contract of the non-Ray child ``Worker`` owned by the sync engine."""

    def recv(
        self, *, src_group_name: str, src_rank: int, async_op: bool = False
    ) -> Any: ...

    def close(self) -> None: ...


def _create_child_sync_worker(
    *,
    parent_address: WorkerAddress,
    world_size: int,
    rank: int,
) -> _ChildSyncWorker:
    """Create a non-Ray child ``Worker`` with a public ``close()`` teardown hook."""
    from rlinf.scheduler import Worker as BaseWorker

    class _VLLMWeightSyncWorker(BaseWorker):
        def close(self) -> None:
            self._shutdown(unregister=True)

    return _VLLMWeightSyncWorker(
        parent_address=parent_address,
        world_size=world_size,
        rank=rank,
    )


@dataclass(kw_only=True)
class RLinfWeightSyncInitInfo(_WeightTransferInitInfoBase):  # type: ignore[valid-type,misc]
    """Initialization payload delivered via ``POST /init_weight_transfer_engine``.

    Attributes:
        parent_group_name: Root worker group name of the owning
            ``VLLMServerWorker``.
        parent_ranks: Rank path of the owning ``VLLMServerWorker`` within its
            group.
        actor_group_name: Name of the source actor worker group.
        is_collocated: Whether actor and rollout share the same GPUs and
            exchange CUDA IPC tensor handles instead of direct CCL tensors.
        worker_to_actor_rank: Source actor rank indexed by each vLLM worker's
            local rank (``dp_index * (tp * pp) + rank_within_dp``) within this
            server instance.
        validate_weight_first_sync: Whether to verify position-sensitive weight
            norms after the first synchronization completes.
    """

    parent_group_name: str
    parent_ranks: list[int]
    actor_group_name: str
    is_collocated: bool = False
    worker_to_actor_rank: list[int] = field(default_factory=list)
    validate_weight_first_sync: bool = False

    def __post_init__(self) -> None:
        if not self.parent_group_name:
            raise ValueError(
                "Expected a non-empty parent_group_name in RLinfWeightSyncInitInfo."
            )
        if not self.parent_ranks or any(
            type(rank) is not int or rank < 0 for rank in self.parent_ranks
        ):
            raise ValueError(
                "Expected non-empty non-negative integer parent_ranks, "
                f"got {self.parent_ranks!r}."
            )
        if not self.actor_group_name:
            raise ValueError(
                "Expected a non-empty actor_group_name in RLinfWeightSyncInitInfo."
            )
        if not self.worker_to_actor_rank or any(
            type(rank) is not int or rank < 0 for rank in self.worker_to_actor_rank
        ):
            raise ValueError(
                "Expected non-empty non-negative integer worker_to_actor_rank, "
                f"got {self.worker_to_actor_rank!r}."
            )


@dataclass
class RLinfWeightSyncUpdateInfo(_WeightTransferUpdateInfoBase):  # type: ignore[valid-type,misc]
    """Per-round update payload delivered via ``POST /update_weights``."""

    expected_version: int | None = None


class RLinfWeightSyncEngine(_WeightTransferEngineBase):  # type: ignore[valid-type,misc]
    """vLLM ``WeightTransferEngine`` receiving buckets over RLinf connections."""

    init_info_cls = RLinfWeightSyncInitInfo
    update_info_cls = RLinfWeightSyncUpdateInfo

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: VllmConfig,
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        """Bind this engine to the local vLLM worker's config, device, and model."""
        if _WeightTransferEngineBase is not object:
            super().__init__(config, vllm_config, device, model)
        else:
            self.config = config
            self.vllm_config = vllm_config
            self.parallel_config = vllm_config.parallel_config
            self.model_config = vllm_config.model_config
            self.device = device
            self.model = model
        self._sync_worker: _ChildSyncWorker | None = None
        self._actor_group_name: str = ""
        self._actor_rank: int = -1
        self._is_collocated: bool = False
        self._weight_norm_dict: dict[str, torch.Tensor] | None = None

    def init_transfer_engine(self, init_info: RLinfWeightSyncInitInfo) -> None:
        """Register this vLLM TP/PP worker as a child RLinf ``Worker``."""
        # Phase 1: release any previous registration before re-initializing.
        self.shutdown()

        # Phase 2: resolve this worker's instance-local rank and source actor.
        worker_rank = (
            self.parallel_config.data_parallel_index * self.parallel_config.world_size
            + self.parallel_config.rank
        )
        total_workers = len(init_info.worker_to_actor_rank)
        if not 0 <= worker_rank < total_workers:
            raise ValueError(
                f"Expected worker_rank in [0, {total_workers}), got {worker_rank}."
            )

        from rlinf.hybrid_engines.weight_syncer.receiver import validate_weight_init
        from rlinf.scheduler import WorkerAddress

        parent_address = WorkerAddress(
            init_info.parent_group_name, ranks=init_info.parent_ranks
        )
        self._sync_worker = _create_child_sync_worker(
            parent_address=parent_address,
            world_size=total_workers,
            rank=worker_rank,
        )
        self._actor_group_name = init_info.actor_group_name
        self._actor_rank = init_info.worker_to_actor_rank[worker_rank]
        self._is_collocated = init_info.is_collocated
        self._weight_norm_dict = (
            validate_weight_init(self.model)
            if init_info.validate_weight_first_sync
            else None
        )

    def _require_sync_worker(self) -> _ChildSyncWorker:
        if self._sync_worker is None:
            raise RuntimeError(
                "RLinfWeightSyncEngine is not initialized; "
                "call init_transfer_engine() first."
            )
        return self._sync_worker

    def start_weight_update(self) -> None:
        """Drain prior device work and open vLLM's layerwise/direct reload."""
        self._require_sync_worker()
        from vllm.model_executor.model_loader.reload import start_reload

        from rlinf.scheduler import Worker

        Worker.torch_platform.synchronize()
        start_reload(self.model)

    def receive_weights(self, update_info: RLinfWeightSyncUpdateInfo) -> None:
        """Receive all weight buckets from the assigned actor rank and load them."""
        sync_worker = self._require_sync_worker()
        from rlinf.hybrid_engines.weight_syncer.receiver import (
            receive_hf_weights,
            unpack_collocated_bucket,
        )
        from rlinf.scheduler import Worker

        is_collocated = self._is_collocated
        device_index = (
            self.device.index
            if self.device.index is not None
            else int(Worker.torch_platform.current_device())
        )

        # Load each bucket through vLLM's parameter weight_loaders; collocated
        # buckets carry reduce_tensor IPC handles that must be unpacked and
        # released per bucket to avoid retaining remote CUDA IPC allocations.
        def _load_bucket(bucket: dict[str, Any]) -> None:
            if is_collocated:
                batch_weights = unpack_collocated_bucket(bucket, device_index)
                try:
                    self.model.load_weights(batch_weights)
                finally:
                    batch_weights.clear()
            else:
                self.model.load_weights(bucket.items())

        received_version = receive_hf_weights(
            sync_worker,
            self._actor_group_name,
            self._actor_rank,
            _load_bucket,
        )
        if (
            update_info.expected_version is not None
            and received_version != update_info.expected_version
        ):
            raise ValueError(
                f"Expected weight version {update_info.expected_version} from "
                f"actor rank {self._actor_rank}, got {received_version}."
            )

    def finish_weight_update(self) -> None:
        """Finalize vLLM's reload lifecycle, run optional first-sync check, and free cache."""
        self._require_sync_worker()
        from vllm.model_executor.model_loader.reload import finish_reload

        from rlinf.hybrid_engines.weight_syncer.receiver import validate_weight_diff
        from rlinf.scheduler import Worker

        finish_reload(self.model, self.model_config, self.device)
        if self._weight_norm_dict is not None:
            baseline = self._weight_norm_dict
            self._weight_norm_dict = None
            diff_keys = validate_weight_diff(self.model, baseline)
            if diff_keys:
                raise RuntimeError(
                    "vLLM validate_weight_first_sync failed; "
                    f"mismatched keys: {diff_keys}"
                )
        Worker.torch_platform.empty_cache()

    def shutdown(self) -> None:
        """Idempotently unregister the child worker and release its connections."""
        worker, self._sync_worker = self._sync_worker, None
        self._weight_norm_dict = None
        if worker is not None:
            worker.close()


@functools.lru_cache(maxsize=1)
def _register_engine_once() -> None:
    try:
        from vllm.distributed.weight_transfer import WeightTransferEngineFactory
    except ImportError:
        return
    try:
        WeightTransferEngineFactory.register_engine(
            "rlinf",
            "rlinf.hybrid_engines.vllm.common.weight_sync",
            "RLinfWeightSyncEngine",
        )
    except ValueError:
        # With all three arguments supplied, vLLM raises ValueError only when
        # "rlinf" is already registered in this process.
        return


def register_weight_sync_plugin() -> None:
    """Register the ``"rlinf"`` backend via vLLM's ``vllm.general_plugins`` hook."""
    _register_engine_once()
