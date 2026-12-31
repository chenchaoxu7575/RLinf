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

"""Manage a vLLM HTTP server and publish its endpoint through RLinf."""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig, OmegaConf

from rlinf.scheduler import Cluster, ErrorPolicy, Worker, WorkerGroup
from rlinf.scheduler.manager import ConnectionManager
from rlinf.utils.logging import get_logger
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.precision import torch_dtype_from_precision
from rlinf.workers.rollout.utils import RankMapper, wait_weight_sync_handles
from rlinf.workers.rollout.vllm.process import VLLMServerProcess


class VLLMServerWorker(Worker):
    """Own one vLLM instance and coordinate generation and RLinf weight sync."""

    def __init__(
        self, cfg: DictConfig, placement: ModelParallelComponentPlacement
    ) -> None:
        super().__init__()
        self._placement = placement
        self._cfg = cfg
        self._process: VLLMServerProcess | None = None

    def _build_server_args(self) -> dict[str, Any]:
        rollout = self._cfg.rollout
        cfg = rollout.vllm
        dtype = torch_dtype_from_precision(rollout.model.precision)
        # FSDP scores the full vocabulary at the policy temperature.
        temperature = OmegaConf.select(
            self._cfg, "algorithm.sampling_params.temperature", default=1.0
        )
        args: dict[str, Any] = {
            "model": rollout.model.model_path,
            "trust_remote_code": rollout.model.trust_remote_code,
            "dtype": str(dtype).removeprefix("torch.") if dtype else "auto",
            "tensor_parallel_size": rollout.tensor_parallel_size,
            "pipeline_parallel_size": rollout.get("pipeline_parallel_size", 1),
            "gpu_memory_utilization": rollout.gpu_memory_utilization,
            "enforce_eager": rollout.get("enforce_eager", False),
            "max_model_len": self._cfg.runner.seq_length,
            # Do not inherit sampling transforms from generation_config.json.
            "generation_config": "vllm",
            "logprobs_mode": "raw_logprobs"
            if temperature == 1
            else "processed_logprobs",
            "enable_prompt_tokens_details": True,
            "enable_chunked_prefill": cfg.enable_chunked_prefill,
            # In-place updates retain live KV. Queued turns can start before
            # the session learns the new version, so never share their prefixes.
            "enable_prefix_caching": cfg.enable_prefix_caching
            and rollout.get("pause_mode") != "in_place",
            "attention_backend": cfg.attention_backend,
            "weight_transfer_config": {"backend": "rlinf"},
        }
        if rollout.get("max_running_requests") is not None:
            args["max_num_seqs"] = rollout.max_running_requests
        for name in (
            "max_num_batched_tokens",
            "kv_cache_memory_bytes",
            "worker_extension_cls",
        ):
            if cfg.get(name) is not None:
                args[name] = cfg[name]
        return args

    def _build_weight_sync_init_info(self) -> dict[str, Any]:
        instance_id = self._placement.rollout_model_instance_id(self._rank)
        ranks_per_instance = self._placement.rollout_gpus_per_process
        rollout_to_actor = RankMapper.get_rollout_rank_to_actor_rank_map(
            self._placement
        )
        worker_to_actor_rank = [
            rollout_to_actor[(instance_id, worker_rank)]
            for worker_rank in range(ranks_per_instance)
        ]
        validate_first_sync = bool(
            self._cfg.rollout.get("validate_weight_first_sync", False)
            and self._cfg.runner.get("resume_dir") is None
        )
        return {
            "parent_group_name": self.worker_address.root_group_name,
            "parent_ranks": list(self.worker_address.rank_path),
            "actor_group_name": self._cfg.actor.group_name,
            "is_collocated": self._placement.is_collocated,
            "worker_to_actor_rank": worker_to_actor_rank,
            "validate_weight_first_sync": validate_first_sync,
        }

    def init_worker(self) -> None:
        """Start vLLM, initialize RLinf weight sync workers, and publish the URL."""
        if self._process is not None:
            raise RuntimeError("vLLM is already running")
        args = self._build_server_args()
        if Cluster().num_nodes > 1:
            bind_host = "0.0.0.0"
            advertise_host = self.worker_info.node_ip
            args["middleware"] = [
                "rlinf.hybrid_engines.vllm.common.peer_whitelist.VLLMPeerWhitelist"
            ]
        else:
            bind_host = "127.0.0.1"
            advertise_host = "127.0.0.1"
        self._process = VLLMServerProcess(
            args,
            self.acquire_free_port(),
            bind_host=bind_host,
            advertise_host=advertise_host,
            engine_keep_alive_s=self._cfg.session_server.engine_keep_alive_s,
        )
        try:
            self._process.start()
            self._process.init_weight_sync(
                self._build_weight_sync_init_info(),
                timeout=Cluster.get_collective_timeout().total_seconds(),
            )
            ConnectionManager.get_proxy().register_http_endpoint(
                self.worker_address.get_name(), self.get_server_url()
            )
        except BaseException:
            try:
                self.stop()
            except Exception as exc:
                self.log_warning(f"Failed to stop vLLM after startup failure: {exc}")
            raise

    @property
    def _server(self) -> VLLMServerProcess:
        if self._process is None:
            raise RuntimeError("Call init_worker() before accessing the vLLM server")
        return self._process

    def get_server_url(self) -> str:
        """Return the advertised HTTP endpoint for inference sessions."""
        return self._server.base_url

    def is_healthy(self) -> bool:
        """Check the managed process and its HTTP listener."""
        return self._process is not None and self._process.is_alive()

    def pause_generation(self, mode: str = "retract") -> None:
        """Freeze active requests and discard stale KV unless explicitly retained."""
        if mode not in ("retract", "in_place"):
            raise ValueError(f"Expected retract or in_place, got {mode!r}")
        self._server.control(
            "/pause", mode="keep", clear_cache="true" if mode == "retract" else "false"
        )

    def sync_model_from_actor(self, *, version: int) -> None:
        """Receive actor weights through the RLinf plugin and verify version commit."""
        self._server.run_weight_update(
            {"expected_version": version},
            weight_version=str(version),
            timeout=Cluster.get_collective_timeout().total_seconds(),
        )
        loaded = self.get_weight_version()
        if loaded != version:
            raise RuntimeError(
                f"Expected version {version} on {self.get_server_url()}, found {loaded}."
            )

    def get_weight_version(self) -> int:
        """Read the committed version from the serving engine."""
        info = self._server.weight_info()
        version = info.get("weight_version") if isinstance(info, dict) else None
        if type(version) is int or (isinstance(version, str) and version.isdecimal()):
            return int(version)
        raise ValueError(f"Expected an integer vLLM weight_version, got {info!r}")

    def continue_generation(self) -> None:
        """Resume inference after the runner verifies every server's version."""
        self._server.control("/resume")

    def stop(self) -> None:
        """Shut down the RLinf sync plugin, unregister the URL, and stop vLLM."""
        if self._process is not None:
            process, self._process = self._process, None
            try:
                if process.is_alive():
                    try:
                        process.shutdown_weight_sync(timeout=5.0)
                    except Exception as exc:
                        self.log_warning(
                            f"Failed to shut down vLLM weight sync before exit: {exc}"
                        )
                ConnectionManager.get_proxy().unregister_http_endpoint(
                    self.worker_address.get_name(), expected_url=process.base_url
                )
            finally:
                process.stop()

    def _shutdown(self, unregister: bool = True) -> None:
        try:
            self.stop()
        finally:
            super()._shutdown(unregister=unregister)

    @classmethod
    def validate_runner_placement(
        cls, placement: ModelParallelComponentPlacement
    ) -> None:
        """Allow disaggregated or collocated single-node-instance vLLM placement."""
        assert placement.is_disaggregated or placement.is_collocated, (
            "AsyncAgentRunner: vLLM supports only disaggregated or "
            f"collocated placement, got {placement.placement_mode}."
        )
        assert placement.rollout_nnodes_per_model_instance == 1, (
            "AsyncAgentRunner: each vLLM server instance must fit on a single node, "
            f"got {placement.rollout_nnodes_per_model_instance} nodes per instance."
        )

    @classmethod
    def validate_async_placement(
        cls,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        cluster: Cluster,
    ) -> None:
        """Validate placement and offload constraints for async vLLM servers."""
        del cluster
        if placement.rollout_nnodes_per_model_instance != 1:
            raise ValueError(
                "Each vLLM server instance must fit on a single node; got "
                f"{placement.rollout_nnodes_per_model_instance} nodes per instance."
            )
        if placement.is_collocated:
            if OmegaConf.select(cfg, "actor.enable_offload", default=False):
                raise ValueError(
                    "Collocated async vLLM keeps the actor and vLLM resident "
                    "concurrently and requires actor.enable_offload=false."
                )
        elif not placement.is_disaggregated:
            raise ValueError(
                "Async agent training with vLLM supports disaggregated or "
                "collocated placement; the current placement mode is "
                f"{placement.placement_mode.name}."
            )
        if cfg.rollout.get("pause_mode") == "in_place":
            get_logger().warning(
                "With rollout.pause_mode=in_place, vLLM resumes in-flight requests "
                "after weight sync with KV computed using older weights, even when "
                "prefix caching is disabled. Use rollout.pause_mode=retract to "
                "recompute KV with the updated weights."
            )

    @classmethod
    def pause_before_initial_sync(cls) -> bool:
        """vLLM requires a pause before the initial weight transfer."""
        return True

    @classmethod
    def sync_weights_from_actor(
        cls, actor: Any, rollout_target: Any, version: int
    ) -> None:
        """Run RLinf's concurrent actor-send and vLLM-receive handshake."""
        # Start actor send and rollout receive concurrently so RLinf's lazy
        # connection handshake and bucket streaming never deadlock. Wait on
        # both handles concurrently so a failure on either side surfaces fast.
        actor_handle = actor.on_error(ErrorPolicy.RAISE).sync_model_to_rollout(
            version=version
        )
        rollout_handle = rollout_target.on_error(
            ErrorPolicy.RAISE
        ).sync_model_from_actor(version=version)
        wait_weight_sync_handles(actor_handle, rollout_handle)
        actor.del_reshard_state_dict().wait()


def connect_session_server(
    session: WorkerGroup, rollout: WorkerGroup, num_instances: int
) -> None:
    """Bind each session server directly to the vLLM instances."""
    urls = rollout.get_server_url().wait()
    if len(urls) != num_instances or not all(urls) or len(set(urls)) != num_instances:
        raise RuntimeError(
            f"Expected one distinct vLLM URL per instance ({num_instances}), received {urls!r}."
        )
    session.set_backend_endpoints(server_urls=urls).wait()
