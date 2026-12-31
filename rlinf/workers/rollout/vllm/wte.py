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

"""Unified vLLM Weight Transfer Engine (WTE) adapter for FSDP actors.

Delegates transport (``ipc``, ``nccl`` with packed + ``use_load_plan``, and
``nccl_m2n`` zero-gather resharding) directly to upstream vLLM's
``WeightTransferTrainerFactory`` while reusing RLinf's batched FSDP2 gather
inside ``FSDPWeightSource.iter_full()``.
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from functools import cached_property
from typing import TYPE_CHECKING, Any

import requests
import torch
import torch.distributed as dist

from rlinf.hybrid_engines.weight_syncer.bucket_syncer import iter_named_tensor_buckets
from rlinf.scheduler import Worker, WorkerAddress
from rlinf.scheduler.manager import ConnectionManager
from rlinf.utils.precision import torch_dtype_from_precision

if TYPE_CHECKING:
    from rlinf.utils.placement import ModelParallelComponentPlacement


def _resolve_rendezvous_endpoint() -> tuple[str, int]:
    worker = Worker.current_worker
    if worker is not None:
        return str(worker.worker_info.node_ip), int(worker.acquire_free_port())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return "127.0.0.1", int(sock.getsockname()[1])


def _get_trainer_factory() -> Any:
    from vllm.distributed.weight_transfer.factory import WeightTransferTrainerFactory

    return WeightTransferTrainerFactory


class MultiHTTPWeightSyncClient:
    """Structural ``VLLMWeightSyncClient`` fanning out to 1..N vLLM HTTP servers."""

    def __init__(
        self,
        urls: list[str],
        *,
        workers_per_server: int = 1,
        timeout: float = 300.0,
    ) -> None:
        if not urls:
            raise ValueError("Expected at least one vLLM server URL")
        self.urls = [u.rstrip("/") for u in urls]
        self.workers_per_server = workers_per_server
        self.timeout = timeout
        self._next_version: str | None = None
        self._sessions = [requests.Session() for _ in self.urls]
        for sess in self._sessions:
            sess.trust_env = False
        self._pool = (
            ThreadPoolExecutor(max_workers=len(self.urls))
            if len(self.urls) > 1
            else None
        )

    def set_next_version(self, version: int | str | None) -> None:
        self._next_version = None if version is None else str(version)

    def _post_one(
        self, idx: int, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        resp = self._sessions[idx].post(
            f"{self.urls[idx]}/{path}", json=payload, timeout=self.timeout
        )
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def _post_all(
        self, path: str, payloads: list[dict[str, Any] | None]
    ) -> list[Any]:
        if self._pool is None:
            return [self._post_one(0, path, payloads[0])]
        futs = [
            self._pool.submit(self._post_one, i, path, payloads[i])
            for i in range(len(self.urls))
        ]
        done, pending = wait(futs, return_when=FIRST_EXCEPTION)
        for fut in done:
            exc = fut.exception()
            if exc is not None:
                for p in pending:
                    p.cancel()
                raise exc
        return [f.result() for f in futs]

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        payloads: list[dict[str, Any]] = []
        base_offset = init_info.get("rank_offset")
        is_m2n = "dst_mesh_dims" in init_info
        for idx in range(len(self.urls)):
            info = dict(init_info)
            if base_offset is not None and len(self.urls) > 1:
                if is_m2n:
                    info["worker_rank_offset"] = (
                        int(base_offset) + idx * self.workers_per_server
                    )
                else:
                    info["rank_offset"] = (
                        int(base_offset) + idx * self.workers_per_server
                    )
            payloads.append({"init_info": info})
        self._post_all("init_weight_transfer_engine", payloads)

    def shutdown_weight_transfer_engine(self) -> None:
        self._post_all("shutdown_weight_transfer_engine", [None] * len(self.urls))

    def start_weight_update(self) -> None:
        self._post_all("start_weight_update", [None] * len(self.urls))

    def update_weights(self, update_info: Any) -> None:
        from vllm.distributed.weight_transfer.clients import _json_safe_update_payload

        safe = {"update_info": _json_safe_update_payload(update_info)}
        self._post_all("update_weights", [safe] * len(self.urls))

    def finish_weight_update(
        self,
        weight_version: str | None = None,
        baseline: dict[str, str] | None = None,
    ) -> None:
        ver = weight_version if weight_version is not None else self._next_version
        body: dict[str, Any] = {}
        if ver is not None:
            body["weight_version"] = ver
        if baseline is not None:
            body["baseline"] = baseline
        results = self._post_all(
            "finish_weight_update", [body or None] * len(self.urls)
        )
        if baseline is not None:
            for url, result in zip(self.urls, results):
                if not result.get("match", True):
                    mismatches = result.get("mismatches", [])
                    raise RuntimeError(
                        f"{len(mismatches)} weights differ from baseline on {url}: "
                        f"{mismatches[:5]}"
                    )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        for sess in self._sessions:
            sess.close()


class FSDPWeightSource:
    """RLinf ``WeightSource`` combining batched FSDP2 gathers with zero-gather M2N."""

    def __init__(
        self,
        state_dict: dict[str, Any],
        param_names: list[str],
        *,
        rank: int,
        device: torch.device,
        bucket_size: int,
        sync_dtype: torch.dtype | None = None,
        discard_non_sender: bool = False,
        is_sender: bool = True,
    ) -> None:
        self._state_dict = state_dict
        self._rank = rank
        self._device = device
        self._bucket_size = bucket_size
        self._sync_dtype = sync_dtype
        self._discard_non_sender = discard_non_sender
        self._is_sender = is_sender
        self._names = [
            name
            for name in sorted(param_names)
            if "_extra_state" not in name and name in state_dict
        ]

    def bind(self, state_dict: dict[str, Any]) -> None:
        self._state_dict = state_dict

    def _wire_dtype(self, dtype: torch.dtype) -> torch.dtype:
        if self._sync_dtype is not None and dtype.is_floating_point:
            return self._sync_dtype
        return dtype

    @cached_property
    def metadata(self) -> list[Any]:
        from vllm.distributed.weight_transfer.base import ParamMeta, _dtensor_layout

        metas: list[Any] = []
        for name in self._names:
            p = self._state_dict[name]
            dtype = self._wire_dtype(p.dtype)
            layout = _dtensor_layout(p)
            if layout is None:
                metas.append(ParamMeta(name, dtype, tuple(p.shape)))
            else:
                owners, mesh_shape, placements = layout
                metas.append(
                    ParamMeta(
                        name,
                        dtype,
                        tuple(p.shape),
                        owners=owners,
                        mesh_shape=mesh_shape,
                        placements=placements,
                    )
                )
        return metas

    def owned_names(self, rank: int) -> list[str]:
        return [m.name for m in self.metadata if m.owners is None or rank in m.owners]

    def implements_iter_full(self) -> bool:
        return True

    def implements_iter_local(self) -> bool:
        return True

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        from vllm.distributed.weight_transfer.base import _is_member

        # Reuse RLinf's batched FSDP2 all-gather (~22 ms vs ~95 ms per-tensor full_tensor).
        items = [
            (name, self._state_dict[name])
            for name in self._names
            if _is_member(self._state_dict[name])
        ]
        if not items:
            return
        discard = self._discard_non_sender and not self._is_sender
        for bucket in iter_named_tensor_buckets(
            items,
            policy_step=0,
            version=0,
            bucket_size=self._bucket_size,
            bucket_device=self._device,
            dtype_resolver=lambda _, dt: self._wire_dtype(dt),
            discard_output=discard,
        ):
            if discard:
                continue
            bucket.pop("total_buckets", None)
            bucket.pop("syncer_policy_step", None)
            bucket.pop("syncer_version", None)
            yield from bucket.items()

    def iter_local(self) -> Iterator[tuple[str, torch.Tensor]]:
        from vllm.distributed.weight_transfer.base import (
            _dtensor_layout,
            _is_member,
            materialize_full_tensor,
        )

        # Zero-gather path for nccl_m2n: yield local FSDP shards directly,
        # batching same-device dtype casts into bucket-bounded flat buffers.
        pending: list[tuple[str, torch.Tensor, torch.dtype, bool]] = []
        cast_bytes = 0

        def _flush(
            chunk: list[tuple[str, torch.Tensor, torch.dtype, bool]],
        ) -> Iterator[tuple[str, torch.Tensor]]:
            by_dtype: dict[torch.dtype, list[int]] = {}
            for idx, (_, tensor, target_dtype, needs_batch_cast) in enumerate(chunk):
                if needs_batch_cast:
                    by_dtype.setdefault(target_dtype, []).append(idx)
            casted: dict[int, torch.Tensor] = {}
            for target_dtype, indices in by_dtype.items():
                total_elems = sum(chunk[i][1].numel() for i in indices)
                flat = torch.empty(total_elems, dtype=target_dtype, device=self._device)
                dst_views: list[torch.Tensor] = []
                src_tensors: list[torch.Tensor] = []
                offset = 0
                for i in indices:
                    src = chunk[i][1]
                    n = src.numel()
                    view = flat.narrow(0, offset, n).view(src.shape)
                    offset += n
                    dst_views.append(view)
                    src_tensors.append(src)
                    casted[i] = view
                torch._foreach_copy_(dst_views, src_tensors)
            for idx, (name, tensor, target_dtype, needs_batch_cast) in enumerate(chunk):
                if needs_batch_cast:
                    yield name, casted[idx]
                elif tensor.dtype != target_dtype or tensor.device != self._device:
                    yield name, tensor.to(device=self._device, dtype=target_dtype)
                else:
                    yield name, tensor

        for name in self._names:
            p = self._state_dict[name]
            if not _is_member(p):
                continue
            layout = _dtensor_layout(p)
            if layout is None:
                local = p
            elif layout[2] is None:
                local = materialize_full_tensor(p)
            else:
                local = p.to_local()
            target_dtype = self._wire_dtype(local.dtype)
            needs_batch_cast = (
                local.device == self._device
                and local.dtype != target_dtype
                and local.numel() > 0
            )
            item_bytes = local.numel() * target_dtype.itemsize if needs_batch_cast else 0
            if pending and needs_batch_cast and cast_bytes + item_bytes > self._bucket_size:
                yield from _flush(pending)
                pending.clear()
                cast_bytes = 0
            pending.append((name, local, target_dtype, needs_batch_cast))
            cast_bytes += item_bytes
            if cast_bytes >= self._bucket_size:
                yield from _flush(pending)
                pending.clear()
                cast_bytes = 0
        if pending:
            yield from _flush(pending)


class WteWeightSyncer:
    """Thin FSDP weight syncer backed by upstream vLLM ``WeightTransferTrainerFactory``."""

    def __init__(
        self,
        group_name: str,
        placement: ModelParallelComponentPlacement,
        *,
        rank: int,
        device: int,
        bucket_size: int,
        sync_precision: int | str | None,
        param_names: list[str],
        backend: str | None = None,
        use_load_plan: bool = True,
        packed: bool = True,
    ) -> None:
        self._placement = placement
        self._rank = rank
        self._device = torch.device(Worker.torch_device_type, device)
        self._bucket_size = bucket_size
        self._sync_dtype = torch_dtype_from_precision(sync_precision)
        self._param_names = list(param_names)
        self._backend = backend or ("nccl" if placement.is_disaggregated else "ipc")
        self._use_load_plan = use_load_plan
        self._packed = packed
        self._engine: Any = None
        self._source: FSDPWeightSource | None = None
        self._client: MultiHTTPWeightSyncClient | None = None

        if rank == 0:
            manager = ConnectionManager.get_proxy()
            urls: list[str] = []
            for instance in range(placement.rollout_num_model_instances):
                receiver = placement.rollout_model_instance_entry_process_rank(instance)
                name = WorkerAddress(group_name, receiver).get_name()
                url = manager.get_http_endpoint(name)
                if not url:
                    raise RuntimeError(f"No vLLM endpoint registered for {name}")
                urls.append(url)
            self._client = MultiHTTPWeightSyncClient(
                urls, workers_per_server=placement.rollout_gpus_per_process
            )

    def _ensure_initialized(self, state_dict: dict[str, Any]) -> None:
        if self._engine is not None:
            return
        actor_world = self._placement.actor_world_size
        rollout_world = self._placement.rollout_world_size
        rollout_tp = self._placement.rollout_tp_size
        self._source = FSDPWeightSource(
            state_dict,
            self._param_names,
            rank=self._rank,
            device=self._device,
            bucket_size=self._bucket_size,
            sync_dtype=self._sync_dtype,
            discard_non_sender=(self._backend == "nccl"),
            is_sender=(self._rank == 0),
        )
        if self._backend == "ipc":
            from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo

            init_info: Any = IPCTrainerInitInfo(
                rank=self._rank,
                packed=self._packed,
                packed_buffer_size_bytes=self._bucket_size,
            )
        else:
            addr_port: list[Any] = (
                list(_resolve_rendezvous_endpoint())
                if self._rank == 0
                else [None, None]
            )
            if dist.is_initialized() and dist.get_world_size() > 1:
                dist.broadcast_object_list(addr_port, src=0)
            master_addr, master_port = str(addr_port[0]), int(addr_port[1])
            if self._backend == "nccl_m2n":
                from vllm.distributed.weight_transfer.m2n_trainer import (
                    M2NTrainerInitInfo,
                )

                dp_size = self._placement.rollout_num_model_instances
                if dp_size * rollout_tp != rollout_world:
                    raise ValueError(
                        "nccl_m2n requires rollout_pipeline_parallel_size=1 "
                        f"(got rollout_world={rollout_world}, "
                        f"instances={dp_size}, tp={rollout_tp})."
                    )
                init_info = M2NTrainerInitInfo(
                    master_address=master_addr,
                    master_port=master_port,
                    world_size=actor_world + rollout_world,
                    num_trainer_ranks=actor_world,
                    dst_mesh_dims=(dp_size, rollout_tp),
                    rank=self._rank,
                )
            elif self._backend == "nccl":
                from vllm.distributed.weight_transfer.nccl_engine import (
                    NCCLTrainerInitInfo,
                )

                init_info = NCCLTrainerInitInfo(
                    master_address=master_addr,
                    master_port=master_port,
                    world_size=1 + rollout_world,
                    packed=self._packed,
                    packed_buffer_size_bytes=self._bucket_size,
                    use_load_plan=self._use_load_plan,
                    rank=self._rank,
                )
            else:
                raise ValueError(f"Unsupported WTE backend: {self._backend!r}")

        self._engine = _get_trainer_factory().trainer_init(
            init_info, client=self._client, source=self._source
        )

    def sync(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        version: int | None = None,
    ) -> None:
        """Stream one sharded FSDP checkpoint to vLLM via upstream WTE."""
        if version is None:
            raise ValueError("Expected the target rollout version")
        if self._client is not None:
            self._client.set_next_version(version)
        first_init = self._engine is None
        try:
            self._ensure_initialized(state_dict)
            assert self._source is not None and self._engine is not None
            _ = self._source.metadata
            if first_init and self._backend == "nccl_m2n":
                # M2NTrainerWeightTransferEngine.trainer_init runs the initial sync.
                return
            self._source.bind(state_dict)
            self._engine.send_weights()
        finally:
            if self._source is not None:
                self._source.bind({})

    def close(self) -> None:
        """Release the upstream WTE engine and HTTP client."""
        try:
            if self._engine is not None:
                self._engine.shutdown()
        finally:
            self._engine = None
            if self._client is not None:
                self._client.close()


__all__ = [
    "FSDPWeightSource",
    "MultiHTTPWeightSyncClient",
    "WteWeightSyncer",
]
