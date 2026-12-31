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

"""Tests for managed vLLM server processes and upstream WTE weight updates.

GPU cases skip when the required CUDA devices or vLLM >= 0.36.0 are unavailable.
"""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
import time
import weakref
from contextlib import ExitStack
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests
import torch
from omegaconf import OmegaConf

from rlinf.scheduler import Cluster, Worker, WorkerAddress
from rlinf.scheduler.manager import ConnectionManager
from rlinf.workers.rollout.utils import create_rollout_weight_syncer
from rlinf.workers.rollout.vllm import process, server_worker
from rlinf.workers.rollout.vllm.server_worker import VLLMServerWorker
from rlinf.workers.rollout.vllm.wte import (
    FSDPWeightSource,
    MultiHTTPWeightSyncClient,
    WteWeightSyncer,
)


@dataclass
class _FakePlacement:
    actor_world_size: int = 4
    rollout_world_size: int = 3
    rollout_tp_size: int = 1
    rollout_num_model_instances: int = 3
    rollout_gpus_per_process: int = 1
    is_disaggregated: bool = True

    def rollout_model_instance_entry_process_rank(self, instance: int) -> int:
        return instance


class _FakeProxy:
    def __init__(self, urls: list[str], group_name: str = "rollout") -> None:
        self._urls = {f"{group_name}:{i}": u for i, u in enumerate(urls)}
        self.lookups = 0

    def get_http_endpoint(self, name: str) -> str | None:
        self.lookups += 1
        return self._urls.get(name)


def _require_vllm_wte():
    return pytest.importorskip("vllm.distributed.weight_transfer.factory")


def test_fsdp_weight_source_preserves_vlm_names_and_casts() -> None:
    _require_vllm_wte()
    sd = {
        "model.language_model.layers.0.weight": torch.ones((2, 3), dtype=torch.float32),
        "model.visual.patch_embed.proj.weight": torch.full(
            (2, 2), 2.0, dtype=torch.float32
        ),
        "model.layers.0._extra_state": torch.zeros(1),
    }
    src = FSDPWeightSource(
        sd,
        list(sd.keys()),
        rank=0,
        device=torch.device("cpu"),
        bucket_size=1024,
        sync_dtype=torch.bfloat16,
    )
    metas = src.metadata
    expected_names = [
        "model.language_model.layers.0.weight",
        "model.visual.patch_embed.proj.weight",
    ]
    assert [m.name for m in metas] == expected_names
    assert all(m.dtype == torch.bfloat16 for m in metas)
    assert src.owned_names(0) == expected_names

    full_items = list(src.iter_full())
    local_items = list(src.iter_local())
    assert [n for n, _ in full_items] == expected_names
    assert [n for n, _ in local_items] == expected_names
    assert torch.equal(local_items[0][1], torch.ones((2, 3), dtype=torch.bfloat16))


def test_fsdp_weight_source_iter_local_batched_cast_chunks() -> None:
    _require_vllm_wte()
    non_contig = torch.arange(12, dtype=torch.float32).view(3, 4).t()
    sd = {
        "a.weight": torch.linspace(-2.0, 2.0, 16, dtype=torch.float32).view(4, 4),
        "b.non_contig": non_contig,
        "c.already_bf16": torch.ones((2, 2), dtype=torch.bfloat16) * 3.0,
        "d.int_buf": torch.tensor([1, 2, 3], dtype=torch.int64),
        "e.weight": torch.full((4, 4), -0.5, dtype=torch.float32),
    }
    # Force multiple chunks (each 4x4 bf16 tensor is 32 bytes).
    src = FSDPWeightSource(
        sd,
        list(sd.keys()),
        rank=0,
        device=torch.device("cpu"),
        bucket_size=40,
        sync_dtype=torch.bfloat16,
    )
    out = dict(src.iter_local())
    assert list(out.keys()) == sorted(sd.keys())
    assert out["a.weight"].dtype == torch.bfloat16
    assert torch.equal(out["a.weight"], sd["a.weight"].to(torch.bfloat16))
    assert out["b.non_contig"].is_contiguous()
    assert torch.equal(out["b.non_contig"], non_contig.to(torch.bfloat16))
    assert out["c.already_bf16"] is sd["c.already_bf16"]
    assert out["d.int_buf"] is sd["d.int_buf"]
    assert torch.equal(out["e.weight"], sd["e.weight"].to(torch.bfloat16))


def test_fsdp_weight_source_discard_non_sender() -> None:
    _require_vllm_wte()
    src = FSDPWeightSource(
        {"a": torch.ones(4, dtype=torch.bfloat16)},
        ["a"],
        rank=1,
        device=torch.device("cpu"),
        bucket_size=1024,
        discard_non_sender=True,
        is_sender=False,
    )
    assert list(src.iter_full()) == []


def test_multi_http_client_offsets_version_and_baseline() -> None:
    client = MultiHTTPWeightSyncClient(
        ["http://h0:8000/", "http://h1:8001", "http://h2:8002"],
        workers_per_server=2,
    )
    calls: list[tuple[int, str, dict | None]] = []
    resp: dict[str, object] = {"match": True}

    def fake_post(idx: int, path: str, payload: dict | None = None):
        calls.append((idx, path, payload))
        return resp

    client._post_one = fake_post  # type: ignore[method-assign]
    try:
        client.init_weight_transfer_engine({"rank_offset": 1, "world_size": 7})
        assert [p["init_info"]["rank_offset"] for _, _, p in calls] == [1, 3, 5]
        calls.clear()

        client.init_weight_transfer_engine(
            {"rank_offset": 4, "world_size": 10, "dst_mesh_dims": [3, 2]}
        )
        m2n_infos = [p["init_info"] for _, _, p in calls]
        assert [info["rank_offset"] for info in m2n_infos] == [4, 4, 4]
        assert [info["worker_rank_offset"] for info in m2n_infos] == [4, 6, 8]
        calls.clear()

        client.set_next_version(42)
        client.finish_weight_update()
        assert [p for _, _, p in calls] == [{"weight_version": "42"}] * 3

        resp = {"match": False, "mismatches": ["w"]}
        with pytest.raises(RuntimeError, match="1 weights differ"):
            client.finish_weight_update(baseline={"w": "abc"})
    finally:
        client.close()


def test_multi_http_client_fails_fast_on_peer_exception() -> None:
    client = MultiHTTPWeightSyncClient(["http://h0:8000", "http://h1:8001"])
    release_server0 = threading.Event()

    def fake_post(idx: int, path: str, payload: dict | None = None):
        if idx == 0:
            release_server0.wait(timeout=5.0)
            return {}
        raise RuntimeError("server 1 failed")

    client._post_one = fake_post  # type: ignore[method-assign]
    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="server 1 failed"):
            client.start_weight_update()
        assert time.monotonic() - start < 1.0
    finally:
        release_server0.set()
        client.close()


@pytest.mark.parametrize(
    ("backend", "is_disagg", "tp", "n_inst", "wps", "expected_name"),
    [
        ("ipc", False, 1, 4, 1, "IPCTrainerInitInfo"),
        ("nccl", True, 1, 3, 1, "NCCLTrainerInitInfo"),
        ("nccl_m2n", True, 4, 1, 4, "M2NTrainerInitInfo"),
    ],
)
def test_wte_weight_syncer_backend_routing_and_offload_release(
    backend: str, is_disagg: bool, tp: int, n_inst: int, wps: int, expected_name: str
) -> None:
    _require_vllm_wte()
    urls = [f"http://127.0.0.1:{18000 + i}" for i in range(n_inst)]
    placement = _FakePlacement(4, n_inst * wps, tp, n_inst, wps, is_disagg)
    proxy = _FakeProxy(urls)
    fake_engine = MagicMock()
    captured: dict[str, object] = {}

    def fake_trainer_init(init_info, *, client, source):
        captured["init_info"] = init_info
        captured["client"] = client
        return fake_engine

    fake_factory = SimpleNamespace(trainer_init=fake_trainer_init)
    with (
        patch(
            "rlinf.workers.rollout.vllm.wte.ConnectionManager.get_proxy",
            return_value=proxy,
        ),
        patch("rlinf.workers.rollout.vllm.wte.Worker.torch_device_type", "cpu"),
        patch(
            "rlinf.workers.rollout.vllm.wte._get_trainer_factory",
            return_value=fake_factory,
        ),
    ):
        syncer = WteWeightSyncer(
            "rollout",
            placement,  # type: ignore[arg-type]
            rank=0,
            device=0,
            bucket_size=4096,
            sync_precision="bf16",
            param_names=["w"],
            backend=backend,
        )
        tensor = torch.ones(4, dtype=torch.bfloat16)
        ref = weakref.ref(tensor)
        sd = {"w": tensor}
        syncer.sync(sd, version=1)
        del sd, tensor
        gc.collect()
        assert ref() is None

        info = captured["init_info"]
        assert type(info).__name__ == expected_name
        if backend == "nccl_m2n":
            assert fake_engine.send_weights.call_count == 0
            assert (info.dst_mesh_dims, info.world_size) == ((1, 4), 8)
            syncer.sync({"w": torch.ones(4, dtype=torch.bfloat16)}, version=2)
            assert fake_engine.send_weights.call_count == 1
        elif backend == "nccl":
            assert (info.world_size, info.use_load_plan) == (1 + n_inst * wps, True)
            assert fake_engine.send_weights.call_count == 1
        else:
            assert (info.packed, fake_engine.send_weights.call_count) == (True, 1)

        syncer.close()
        fake_engine.shutdown.assert_called_once()

        # Non-zero actor ranks skip ConnectionManager RPCs and HTTP sessions.
        lookups_before = proxy.lookups
        worker_syncer = WteWeightSyncer(
            "rollout",
            placement,  # type: ignore[arg-type]
            rank=1,
            device=0,
            bucket_size=4096,
            sync_precision="bf16",
            param_names=["w"],
            backend=backend,
        )
        assert proxy.lookups == lookups_before
        assert worker_syncer._client is None
        worker_syncer.close()


def test_validate_session_config_and_placement_reject_invalid_wte_backend() -> None:
    from rlinf.workers.rollout.vllm.agentic_adapter import VLLMSessionBackend

    cfg = OmegaConf.create(
        {
            "rollout": {
                "pipeline_parallel_size": 1,
                "vllm": {
                    "backend_type": "server",
                    "weight_transfer_backend": "invalid_backend",
                },
            },
            "actor": {"training_backend": "fsdp", "enable_offload": False},
        }
    )
    with pytest.raises(ValueError, match="weight_transfer_backend"):
        VLLMSessionBackend.validate_session_config(cfg, placement_factory=lambda: None)

    cluster = SimpleNamespace(num_nodes=1)
    disagg = SimpleNamespace(
        is_collocated=False, is_disaggregated=True, actor_world_size=2
    )
    colloc = SimpleNamespace(
        is_collocated=True,
        is_disaggregated=False,
        actor_world_size=2,
        rollout_num_model_instances=2,
    )

    cfg.rollout.vllm.weight_transfer_backend = "ipc"
    with pytest.raises(ValueError, match="Disaggregated"):
        VLLMServerWorker.validate_async_placement(cfg, disagg, cluster)

    cfg.rollout.vllm.weight_transfer_backend = "nccl"
    with pytest.raises(ValueError, match="Collocated"):
        VLLMServerWorker.validate_async_placement(cfg, colloc, cluster)

    cfg.rollout.vllm.weight_transfer_backend = "nccl_m2n"
    cfg.rollout.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline_parallel_size=1"):
        VLLMServerWorker.validate_async_placement(cfg, disagg, cluster)

    cfg.rollout.pipeline_parallel_size = 1
    with patch.dict(os.environ, {"NCCL_CUMEM_ENABLE": "0"}):
        with pytest.raises(ValueError, match="NCCL_CUMEM_ENABLE=1"):
            VLLMServerWorker.validate_async_placement(cfg, disagg, cluster)


class Receiver(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if self.path == "/weight_info":
            self.wfile.write(
                json.dumps({"weight_version": self.server.version}).encode()
            )

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        with open(os.environ["TEST_LOG"], "a") as log:
            print(json.dumps([self.path, body]), file=log)
        if self.path == "/finish_weight_update":
            self.server.version = body["weight_version"]
        self.send_response(500 if self.path == os.environ.get("TEST_FAILURE") else 200)
        self.end_headers()


def _serve_test_model(args, parent_pid, engine_keep_alive_s):
    os.setpgrp()
    process._configure_server_env(
        args["weight_transfer_config"]["backend"], engine_keep_alive_s
    )
    assert os.environ["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] == "37"
    assert args["model"] == "test-model"
    assert args["host"] == "127.0.0.1"
    assert args["weight_transfer_config"] == {"backend": "ipc"}
    assert args["pipeline_parallel_size"] == 1
    assert args["dtype"] == "bfloat16"
    assert args["max_num_seqs"] == 4
    assert args["logprobs_mode"] == "raw_logprobs"
    assert args["enable_prompt_tokens_details"]
    assert args["max_model_len"] == 64
    assert args["gpu_memory_utilization"] == 0.15
    assert args["enable_prefix_caching"] is False
    assert os.environ["VLLM_SERVER_DEV_MODE"] == "1"
    assert os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "1"
    assert sys.executable == os.environ["TEST_PYTHON"]
    assert "MASTER_PORT" not in os.environ
    assert os.getppid() == parent_pid
    with HTTPServer((args["host"], args["port"]), Receiver) as srv:
        srv.version = None
        srv.serve_forever()


@pytest.fixture
def server(tmp_path, monkeypatch):
    from rlinf.config import validate_rollout_cfg

    monkeypatch.setenv("TEST_LOG", str(tmp_path / "requests"))
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("MASTER_PORT", "12345")
    monkeypatch.setattr(process, "_run_vllm_server", _serve_test_model)
    cfg = OmegaConf.create(
        {
            "runner": {"seq_length": 64},
            "session_server": {"engine_keep_alive_s": 37},
            "rollout": {
                "rollout_backend": "vllm",
                "return_logprobs": True,
                "model": {
                    "model_path": "test-model",
                    "model_type": "qwen2.5",
                    "precision": "bf16",
                },
                "max_running_requests": 4,
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.15,
                "vllm": {
                    "backend_type": "server",
                    "enable_prefix_caching": False,
                },
            },
        }
    )
    validate_rollout_cfg(cfg.rollout, OmegaConf.create({}))
    # Run the real process manager without a Ray cluster or port lock.
    monkeypatch.setattr(Worker, "__init__", lambda self: None)
    monkeypatch.setattr(
        Worker, "acquire_free_port", lambda self: Cluster.find_free_port()
    )
    manager = ConnectionManager()
    monkeypatch.setattr(ConnectionManager, "get_proxy", lambda: manager)
    worker = VLLMServerWorker(cfg, SimpleNamespace(is_disaggregated=False))
    worker._worker_address = WorkerAddress("rollout", 0)
    try:
        yield worker
    finally:
        worker.stop()


def test_in_place_keeps_private_kv_and_uses_server_capacity_default(server):
    cfg = server._cfg
    cfg.rollout.vllm.enable_prefix_caching = True
    cfg.rollout.pause_mode = "in_place"
    del cfg.rollout.max_running_requests
    cfg.algorithm = {"sampling_params": {"temperature": 0.7}}
    args = server._build_server_args()
    assert not args["enable_prefix_caching"]
    assert "max_num_seqs" not in args
    assert args["logprobs_mode"] == "processed_logprobs"
    assert args["generation_config"] == "vllm"


def test_disaggregated_server_preserves_pipeline_ranks(server):
    worker = server
    cfg = worker._cfg
    cfg.rollout.pipeline_parallel_size = 2
    receiver = VLLMServerWorker(cfg, SimpleNamespace(is_disaggregated=True))
    args = receiver._build_server_args()
    assert args["weight_transfer_config"] == {"backend": "nccl"}
    assert args["tensor_parallel_size"] == 1
    assert args["pipeline_parallel_size"] == 2


@pytest.mark.parametrize("num_nodes,rank", [(1, 0), (2, 1), (2, 2)])
def test_nccl_listener_uses_discovered_nodes(server, num_nodes, rank):
    cfg = server._cfg
    cfg.cluster = {"num_nodes": 0}
    cfg.actor = {"group_name": "actor"}
    placement = SimpleNamespace(
        is_disaggregated=True,
        actor_world_size=2,
        rollout_num_model_instances=3,
        rollout_model_instance_id=lambda r: r,
    )
    receiver = VLLMServerWorker(cfg, placement)
    receiver._rank = rank
    receiver._worker_address = WorkerAddress("rollout", rank)
    receiver._worker_info = SimpleNamespace(node_ip="10.0.0.1")
    with (
        patch.object(
            server_worker, "Cluster", return_value=SimpleNamespace(num_nodes=num_nodes)
        ),
        patch.object(server_worker.WorkerManager, "get_proxy") as manager,
        patch.object(server_worker, "VLLMServerProcess") as launch,
    ):
        sender = manager.return_value.get_worker_info
        sender.return_value = SimpleNamespace(node_ip="10.0.0.2")
        receiver.init_worker()
        try:
            args = launch.call_args.args[0]
            if num_nodes == 1:
                assert launch.call_args.kwargs["host"] == "127.0.0.1"
                assert "middleware" not in args
                sender.assert_not_called()
            else:
                assert launch.call_args.kwargs["host"] == "10.0.0.1"
                assert args["rlinf_wte_sender_ip"] == "10.0.0.2"
                assert args["middleware"] == [
                    "rlinf.workers.rollout.vllm.process.WtePeerWhitelist"
                ]
                sender.assert_called_once_with(WorkerAddress("actor", 0))
        finally:
            receiver.stop()


def test_multinode_control_paths_require_the_registered_peer():
    owner, actor, other = "10.0.0.1", "10.0.0.2", "10.0.0.3"
    args = SimpleNamespace(host=owner, rlinf_wte_sender_ip=actor)
    app = SimpleNamespace(state=SimpleNamespace(args=args))

    async def handler(scope, receive, send):
        await send({"type": "http.response.start", "status": 200})

    middleware = process.WtePeerWhitelist(handler)

    def status(peer, path):
        messages = []

        async def send(message):
            messages.append(message)

        scope = {
            "app": app,
            "type": "http",
            "client": (peer, 1234) if peer else None,
            "path": path,
            "headers": [(b"x-forwarded-for", b"127.0.0.1")],
        }
        asyncio.run(middleware(scope, None, send))
        return messages[0]["status"]

    for path in ("/pause", "/resume", "/weight_info", "/health", "/collective_rpc"):
        assert status(owner, path) == 200
        assert status("127.0.0.1", path) == 200
        assert status(actor, path) == status(other, path) == 403
    for path in (
        "/init_weight_transfer_engine",
        "/start_weight_update",
        "/update_weights",
        "/finish_weight_update",
        "/shutdown_weight_transfer_engine",
    ):
        assert status(actor, path) == 200
        assert status(other, path) == status(None, path) == 403
    assert status(actor, "/update_weights/") == 403
    assert status(other, "/v1/completions") == 200


def test_server_and_actor_use_one_initialized_receiver(server, tmp_path):
    worker = server
    assert not worker.is_healthy()
    worker.init_worker()
    assert worker.is_healthy()
    assert os.environ["MASTER_PORT"] == "12345"
    with pytest.raises(ValueError, match="weight_version"):
        worker.sync_model_from_actor(version=0)
    with pytest.raises(ValueError, match="retract"):
        worker.pause_generation("abort")
    manager = ConnectionManager.get_proxy()
    name = worker.worker_address.get_name()
    assert manager.get_http_endpoint(name) == worker.get_server_url()
    worker._cfg.rollout.group_name = "rollout"
    placement = _FakePlacement(
        actor_world_size=1,
        rollout_world_size=1,
        rollout_tp_size=1,
        rollout_num_model_instances=1,
        rollout_gpus_per_process=1,
        is_disaggregated=False,
    )
    weights = {
        "model.language_model.embed_tokens.weight": torch.ones(2),
        "model.visual.patch_embed.proj.weight": torch.ones(2),
    }

    class _FakeUpstreamEngine:
        def __init__(self, client, source):
            self._client = client
            self._source = source
            self._client.init_weight_transfer_engine({})

        def send_weights(self):
            self._client.start_weight_update()
            self._client._post_all(
                "update_weights",
                [{"update_info": {"names": list(self._source._names)}}],
            )
            self._client.finish_weight_update()

        def shutdown(self):
            pass

    fake_factory = SimpleNamespace(
        trainer_init=lambda info, *, client, source: _FakeUpstreamEngine(client, source)
    )
    with (
        ExitStack() as resources,
        patch.object(Worker, "torch_device_type", "cpu"),
        patch.object(FSDPWeightSource, "metadata", []),
        patch(
            "rlinf.workers.rollout.vllm.wte._get_trainer_factory",
            return_value=fake_factory,
        ),
        patch.dict(
            sys.modules,
            {
                "vllm.distributed.weight_transfer.ipc_engine": SimpleNamespace(
                    IPCTrainerInitInfo=lambda **kw: SimpleNamespace(**kw)
                )
            },
        ),
    ):
        syncer = create_rollout_weight_syncer(
            worker._cfg.rollout,
            placement,  # type: ignore[arg-type]
            rank=0,
            device=0,
            bucket_size=32,
            sync_precision=None,
            param_names=list(weights),
            send_hf_weights=lambda *a, **kw: None,
        )
        resources.callback(syncer.close)
        for version in (0, 7):
            worker.pause_generation()
            syncer.sync(weights, version=version)
            worker.sync_model_from_actor(version=version)
            with pytest.raises(RuntimeError, match=f"Expected version {version + 1}"):
                worker.sync_model_from_actor(version=version + 1)
            worker.continue_generation()
    worker.stop()
    assert not worker.is_healthy()
    assert manager.get_http_endpoint(name) is None
    records = (tmp_path / "requests").read_text().splitlines()
    expected = [
        ["/pause?mode=keep&clear_cache=true", {}],
        ["/init_weight_transfer_engine", {"init_info": {}}],
        ["/start_weight_update", {}],
        ["/update_weights", {"update_info": {"names": sorted(weights)}}],
        ["/finish_weight_update", {"weight_version": "0"}],
        ["/resume", {}],
        ["/pause?mode=keep&clear_cache=true", {}],
        ["/start_weight_update", {}],
        ["/update_weights", {"update_info": {"names": sorted(weights)}}],
        ["/finish_weight_update", {"weight_version": "7"}],
        ["/resume", {}],
    ]
    assert [json.loads(line) for line in records] == expected


def test_failed_server_init_releases_receiver(server, tmp_path, monkeypatch):
    worker = server
    monkeypatch.setenv("TEST_FAILURE", "/init_weight_transfer_engine")
    worker.init_worker()
    assert worker.is_healthy()
    worker.pause_generation("in_place")
    client = MultiHTTPWeightSyncClient([worker.get_server_url()])
    try:
        with pytest.raises(requests.HTTPError):
            client.init_weight_transfer_engine({})
    finally:
        client.close()
        worker.stop()
    assert not worker.is_healthy()
    with pytest.raises(RuntimeError, match="init_worker"):
        worker.get_server_url()
    assert "clear_cache=false" in (tmp_path / "requests").read_text()
    assert "/resume" not in (tmp_path / "requests").read_text()


class _IPv6Receiver(HTTPServer):
    address_family = socket.AF_INET6


def _serve_ipv6(args, parent_pid, engine_keep_alive_s):
    os.setpgrp()
    with _IPv6Receiver((args["host"], args["port"]), Receiver) as srv:
        srv.serve_forever()


@pytest.mark.skipif(not socket.has_ipv6, reason="IPv6 unavailable")
def test_server_owns_ipv6_listener(monkeypatch):
    with socket.socket(socket.AF_INET6) as probe:
        try:
            probe.bind(("::1", 0))
        except OSError:
            pytest.skip("IPv6 loopback unavailable")
        port = probe.getsockname()[1]
    monkeypatch.setattr(process, "_run_vllm_server", _serve_ipv6)
    launcher = process.VLLMServerProcess({}, port, host="::1", engine_keep_alive_s=37)
    try:
        assert launcher.base_url == f"http://[::1]:{port}"
        launcher.start()
        assert launcher.is_alive()
    finally:
        launcher.stop()


@pytest.mark.parametrize("engine_timeout", [None, 1200])
def test_launcher_allows_vllm_ready_window_but_bounds_startup(
    monkeypatch, engine_timeout
):
    if engine_timeout is None:
        monkeypatch.delenv("VLLM_ENGINE_READY_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("VLLM_ENGINE_READY_TIMEOUT_S", str(engine_timeout))
    launcher = process.VLLMServerProcess({}, 0, engine_keep_alive_s=37)
    with (
        patch.object(process, "time") as clock,
        patch.object(process.mp, "get_context"),
        patch.object(launcher, "is_alive", return_value=False) as health,
        patch.object(launcher, "stop") as stop,
    ):
        clock.monotonic.side_effect = [0, engine_timeout or 600, 10000]
        with pytest.raises(TimeoutError, match="was not ready"):
            launcher.start()
        health.assert_called_once()
        stop.assert_called_once()


def test_launcher_rejects_foreign_listener_before_spawn():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        launcher = process.VLLMServerProcess(
            {}, other.getsockname()[1], engine_keep_alive_s=37
        )
        with pytest.raises(OSError):
            launcher.start()
        assert launcher._proc is None
        launcher.stop()


def test_launcher_rejects_foreign_listener_after_spawn():
    from threading import Thread

    with HTTPServer(("127.0.0.1", 0), Receiver) as other:
        thread = Thread(target=other.serve_forever)
        thread.start()
        launcher = process.VLLMServerProcess(
            {}, other.server_port, engine_keep_alive_s=37
        )
        try:
            launcher._proc = process.mp.get_context("spawn").Process(
                target=time.sleep, args=(30,)
            )
            launcher._proc.start()
            assert requests.get(launcher.base_url + "/health", timeout=3).ok
            assert not launcher.is_alive()
        finally:
            launcher.stop()
            other.shutdown()
            thread.join()


def _leave_child_running(args, parent_pid, engine_keep_alive_s):
    os.setpgrp()
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(os.environ["TEST_PID"]).write_text(str(child.pid))


def test_launcher_stops_workers_after_leader_exit(monkeypatch, tmp_path):
    import psutil

    monkeypatch.setattr(process, "_run_vllm_server", _leave_child_running)
    marker = tmp_path / "pid"
    monkeypatch.setenv("TEST_PID", str(marker))
    launcher = process.VLLMServerProcess(
        {}, Cluster.find_free_port(), engine_keep_alive_s=37
    )
    with pytest.raises(RuntimeError, match="exited during startup"):
        launcher.start()
    assert launcher._proc is None
    pid = int(marker.read_text())
    deadline = time.monotonic() + 5
    while psutil.pid_exists(pid):
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        if time.monotonic() > deadline:
            pytest.fail("Engine survived the exit of the server process")
        time.sleep(0.05)


def test_watchdog_stops_service_after_worker_death():
    import psutil

    service = (
        "import os,sys; "
        "from rlinf.workers.rollout.vllm.process import _watch_parent; "
        "_watch_parent(int(sys.argv[1]))"
    )
    parent_code = (
        "import os, subprocess, sys, time; "
        f"p=subprocess.Popen([sys.executable, '-c', {service!r}, str(os.getpid())], start_new_session=True); "
        "print(p.pid, flush=True); time.sleep(60)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", parent_code], stdout=subprocess.PIPE
    ) as parent:
        child = psutil.Process(int(parent.stdout.readline()))
        parent.kill()
        parent.wait(timeout=5)
        try:
            deadline = time.monotonic() + 20
            while child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                if time.monotonic() > deadline:
                    pytest.fail("Service survived the death of its owner")
                time.sleep(0.05)
        finally:
            if child.is_running():
                child.kill()


def _has_live_vllm_wte_env(min_gpus: int, transport: str) -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() < min_gpus:
        return False
    cuda_ver = torch.version.cuda or ""
    if not cuda_ver or int(cuda_ver.split(".")[0]) < 13:
        return False
    if transport == "nccl_m2n" and importlib.util.find_spec("nccl.m2n") is None:
        return False
    try:
        from importlib.metadata import version as pkg_version

        from packaging.version import parse

        return parse(pkg_version("vllm")) >= parse("0.36.0")
    except Exception:
        return False


_TINY_VOCAB = 256
_TINY_HIDDEN = 128
_TINY_INTER = 256
_TINY_LAYER = "model.layers.0."
_TINY_TOKENS = (9, 177, 21)


def _tiny_checkpoint(version: int) -> dict[str, torch.Tensor]:
    embedding = torch.zeros(_TINY_VOCAB, _TINY_HIDDEN, dtype=torch.bfloat16)
    embedding[:, 0] = 1
    head = torch.zeros_like(embedding)
    head[_TINY_TOKENS[version], 0] = 0.5 if version == 0 else 2 + version
    norm = torch.full((_TINY_HIDDEN,), float(version + 1), dtype=torch.float32)
    q = torch.arange(_TINY_HIDDEN, dtype=torch.bfloat16).expand(_TINY_HIDDEN, -1).T
    return {
        "model.embed_tokens.weight": embedding,
        _TINY_LAYER + "self_attn.q_proj.weight": q * (version + 1),
        _TINY_LAYER + "self_attn.k_proj.weight": torch.full(
            (_TINY_HIDDEN, _TINY_HIDDEN), version + 2, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "self_attn.v_proj.weight": torch.zeros(
            _TINY_HIDDEN, _TINY_HIDDEN, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "self_attn.o_proj.weight": torch.zeros(
            _TINY_HIDDEN, _TINY_HIDDEN, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "mlp.gate_proj.weight": torch.full(
            (_TINY_INTER, _TINY_HIDDEN), version + 3, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "mlp.up_proj.weight": torch.full(
            (_TINY_INTER, _TINY_HIDDEN), version + 4, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "mlp.down_proj.weight": torch.zeros(
            _TINY_HIDDEN, _TINY_INTER, dtype=torch.bfloat16
        ),
        _TINY_LAYER + "input_layernorm.weight": norm.clone(),
        _TINY_LAYER + "post_attention_layernorm.weight": norm.clone(),
        "model.norm.weight": norm.clone(),
        "lm_head.weight": head,
    }


def _make_tiny_llama_checkpoint(path: Path) -> None:
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    path.mkdir(parents=True, exist_ok=True)
    cfg = LlamaConfig(
        vocab_size=_TINY_VOCAB,
        hidden_size=_TINY_HIDDEN,
        intermediate_size=_TINY_INTER,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )
    cfg.architectures = ["LlamaForCausalLM"]
    cfg.save_pretrained(path)
    (path / "generation_config.json").write_text('{"do_sample": true, "top_k": 1}')
    tokens = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, _TINY_VOCAB)]
    tk = Tokenizer(
        models.WordLevel(dict(zip(tokens, range(_TINY_VOCAB))), unk_token="<unk>")
    )
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tk, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(path)
    save_file(
        {k: v.contiguous() for k, v in _tiny_checkpoint(0).items()},
        str(path / "model.safetensors"),
        metadata={"format": "pt"},
    )


class TinyWeightProbe:
    """vLLM worker extension verifying resident WTE shards against the oracle."""

    def verify_wte_shards(self, version: str) -> dict:
        import vllm
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        rank = get_tensor_model_parallel_rank()
        world = get_tensor_model_parallel_world_size()
        weights = _tiny_checkpoint(int(version))
        model = self.model_runner.get_model()
        expected = {}
        for target, source in (
            ("model.embed_tokens", "model.embed_tokens"),
            ("lm_head", "lm_head"),
        ):
            module = model.get_submodule(target)
            bounds = module.shard_indices
            expected[target + ".weight"] = weights[source + ".weight"][
                bounds.org_vocab_start_index : bounds.org_vocab_end_index
            ]

        def shard(suffix: str, dim: int) -> torch.Tensor:
            return weights[_TINY_LAYER + suffix + ".weight"].chunk(world, dim=dim)[rank]

        expected[_TINY_LAYER + "self_attn.qkv_proj.weight"] = torch.cat(
            [shard("self_attn." + n + "_proj", 0) for n in ("q", "k", "v")]
        )
        expected[_TINY_LAYER + "mlp.gate_up_proj.weight"] = torch.cat(
            [shard("mlp." + n + "_proj", 0) for n in ("gate", "up")]
        )
        for n in ("self_attn.o_proj", "mlp.down_proj"):
            expected[_TINY_LAYER + n + ".weight"] = shard(n, 1)
        for n in (
            "model.norm.weight",
            _TINY_LAYER + "input_layernorm.weight",
            _TINY_LAYER + "post_attention_layernorm.weight",
        ):
            expected[n] = weights[n]
        parameters = dict(model.named_parameters())
        assert set(parameters) == set(expected), set(parameters) ^ set(expected)
        for name, oracle in expected.items():
            torch.testing.assert_close(
                parameters[name].detach().cpu(),
                oracle.to(torch.bfloat16),
                rtol=0,
                atol=0,
                msg=lambda s: f"{name}: {s}",
            )
        return {
            "gpu_uuid": str(
                torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            ),
            "parameters_matched": len(expected),
            "version": version,
            "vllm": vllm.__version__,
        }


@pytest.mark.placement
@pytest.mark.parametrize("transport", ["ipc", "nccl", "nccl_m2n"])
def test_live_vllm_server_wte_version_handoff(
    tmp_path: Path, transport: str, monkeypatch: pytest.MonkeyPatch
):
    """Verify live FSDP -> WTE -> vLLM 0.36.0 server updates and session versions."""
    min_gpus = 1 if transport == "ipc" else 2
    if not _has_live_vllm_wte_env(min_gpus, transport):
        pytest.skip(f"Requires >= {min_gpus} CUDA 13 GPU(s) and vllm >= 0.36.0")
    if transport == "nccl_m2n":
        monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")

    from rlinf.config import validate_cfg
    from rlinf.data.schema.reasoning_results import DiscardedGroup
    from rlinf.runners.async_agent_runner import AsyncAgentRunner
    from rlinf.scheduler import NodePlacementStrategy
    from rlinf.utils.placement import ModelParallelComponentPlacement
    from rlinf.workers.actor.ma_fsdp_actor_worker import MAFSDPActor
    from rlinf.workers.agent.agent_loop import MultiAgentLoopWorker
    from rlinf.workers.rollout.utils import (
        get_rollout_backend_worker,
        launch_session_server,
    )
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

    model_path = tmp_path / "model"
    _make_tiny_llama_checkpoint(model_path)
    placement_cfg = (
        {"actor,rollout,reward": "0"}
        if transport == "ipc"
        else {"actor,reward": "0", "rollout": "1"}
    )
    cfg = OmegaConf.create(
        {
            "cluster": {"num_nodes": 1, "component_placement": placement_cfg},
            "runner": {
                "type": "reasoning",
                "task_type": "reasoning",
                "async_mode": True,
                "max_epochs": 1,
                "seq_length": 512,
                "resume_dir": None,
                "logger": {
                    "log_path": str(tmp_path),
                    "project_name": "rlinf",
                    "experiment_name": f"wte_{transport}",
                    "logger_backends": None,
                },
            },
            "algorithm": {
                "group_size": 2,
                "n_minibatches": 1,
                "training_batch_size_per_gpu": 1,
                "logprob_forward_micro_batch_size": 1,
                "recompute_logprobs": False,
                "adv_type": "grpo_dynamic",
                "entropy_op_type": "torch",
                "normalize_advantages": False,
                "loss_type": "actor",
                "loss_agg_func": "token-mean",
                "kl_beta": 0.0,
                "kl_penalty_type": "low_var_kl",
                "ratio_clip_eps": 0.2,
                "entropy_bonus": 0.0,
                "calculate_entropy": False,
                "sampling_params": {
                    "do_sample": False,
                    "temperature": 1.0,
                    "max_new_tokens": 1,
                    "top_k": -1,
                    "top_p": 1.0,
                    "stop": ["</search>", "</answer>", "<|im_end|>"],
                    "no_stop_trim": True,
                },
            },
            "data": {
                "max_prompt_length": 32,
                "rollout_batch_size": 1,
                "val_rollout_batch_size": None,
                "shuffle": False,
                "num_workers": 0,
                "seed": 1234,
            },
            "agentloop": {
                "group_name": "AgentLoopGroup",
                "task_name": "tiny",
                "is_dynamic_rollout_batch": True,
                "print_outputs": False,
            },
            "rollout_buffer": {"group_name": "RolloutBufferGroup"},
            "session_server": {
                "host": "127.0.0.1",
                "port": 0,
                "enable": True,
                "verify_assembly": True,
            },
            "reward": {"use_reward_model": False},
            "critic": {"use_critic_model": False},
            "actor": {
                "group_name": "ActorGroup",
                "training_backend": "fsdp",
                "enable_offload": False,
                "seed": 1234,
                "sync_bucket_capacity": 65536,
                "sync_precision": "bf16",
                "model": {
                    "model_type": "qwen2.5",
                    "model_path": str(model_path),
                    "precision": "fp32",
                    "seq_length": 512,
                    "encoder_seq_length": 512,
                },
                "optim": {
                    "optimizer": "adam",
                    "lr": 1.0e-6,
                    "lr_scheduler": "constant",
                    "total_training_steps": 3,
                    "lr_warmup_steps_ratio": 0.0,
                    "min_lr": 0.0,
                    "clip_grad": 1.0,
                    "adam_beta1": 0.9,
                    "adam_beta2": 0.95,
                    "adam_eps": 1.0e-5,
                    "weight_decay": 0.0,
                },
                "tokenizer": {
                    "tokenizer_model": str(model_path),
                    "use_fast": True,
                    "trust_remote_code": False,
                    "padding_side": "right",
                },
                "fsdp_config": {
                    "strategy": "fsdp2",
                    "sharding_strategy": "full_shard",
                    "gradient_checkpointing": False,
                    "use_liger_kernel": False,
                    "mixed_precision": {
                        "param_dtype": "bf16",
                        "reduce_dtype": "fp32",
                        "buffer_dtype": "fp32",
                    },
                },
            },
            "rollout": {
                "group_name": "RolloutGroup",
                "rollout_backend": "vllm",
                "pause_mode": "retract" if transport == "ipc" else "in_place",
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "max_running_requests": 4,
                "enforce_eager": True,
                "gpu_memory_utilization": 0.15,
                "return_logprobs": True,
                "detokenize": True,
                "model": {
                    "model_path": str(model_path),
                    "model_type": "qwen2.5",
                    "precision": "bf16",
                    "trust_remote_code": False,
                },
                "vllm": {
                    "backend_type": "server",
                    "weight_transfer_backend": transport,
                    "attention_backend": "FLASH_ATTN",
                    "kv_cache_memory_bytes": 268435456,
                    "worker_extension_cls": "test_wte_transport.TinyWeightProbe",
                },
            },
        }
    )
    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = ModelParallelComponentPlacement(cfg, cluster)
    with ExitStack() as stack:

        def launch(cls, name, strategy, *args):
            group = cls.create_group(cfg, *args).launch(
                cluster=cluster, placement_strategy=strategy, name=name
            )
            stack.callback(group.shutdown)
            return group

        strategy = placement.get_strategy("rollout")
        rollout = launch(
            get_rollout_backend_worker(cfg),
            cfg.rollout.group_name,
            strategy,
            placement,
        )
        actor = launch(
            MAFSDPActor,
            cfg.actor.group_name,
            placement.get_strategy("actor"),
            placement,
        )
        session, router = launch_session_server(cfg, cluster, strategy)
        stack.callback(session.shutdown)
        assert router is None
        agent_loop = launch(
            MultiAgentLoopWorker,
            cfg.agentloop.group_name,
            NodePlacementStrategy([0]),
            placement,
        )
        dataset = range(cfg.data.rollout_batch_size)
        buffer = launch(
            RolloutBufferWorker,
            cfg.rollout_buffer.group_name,
            NodePlacementStrategy([0]),
            dataset,
        )
        runner = AsyncAgentRunner(
            cfg,
            placement,
            train_dataset=dataset,
            val_dataset=None,
            rollout=rollout,
            inference=None,
            actor=actor,
            reward=None,
            agent_loop=agent_loop,
            rollout_buffer=buffer,
            session_server=session,
        )
        runner.init_workers()
        stack.callback(runner._stop_rollouts)
        urls = rollout.get_server_url().wait()
        assert len(urls) == 1

        async def probe_generate(proxy, group_id: int) -> dict:
            try:
                sid = await proxy.create_session(group_id, 0, 2, "tiny")
                output = await proxy.generate(
                    group_id, sid, [4, 5, 6], {"max_new_tokens": 1}
                )
                await proxy.abort(group_id, reason="probe done")
                return output
            finally:
                await proxy.aclose()

        for version, target in enumerate(_TINY_TOKENS):
            if version:
                actor.load_model_with_state_dict(
                    _tiny_checkpoint(version), cpu_offload=False, full_state_dict=True
                ).wait()
            runner._sync_weights_for_instances(version=version)
            runner.rollout_buffer.set_loaded_versions(
                runner._rollout_loaded_versions
            ).wait()
            runner._push_loaded_versions_to_session_servers()
            runner.timer.consume_durations()
            assert rollout.get_weight_version().wait() == [version]
            assert session.min_loaded_version().wait() == [version]

            proof = requests.post(
                urls[0] + "/collective_rpc",
                json={"method": "verify_wte_shards", "args": [str(version)]},
                timeout=30,
            )
            proof.raise_for_status()
            (verification,) = proof.json()["results"]
            assert verification["parameters_matched"] == 9

            output = asyncio.run(probe_generate(session.get_proxy(), version))
            discarded = runner.agent_output_channel.get()
            assert (
                isinstance(discarded, DiscardedGroup) and discarded.group_id == version
            )
            assert int(output["weight_version"]) == version
            assert output["output_ids"] == [target]
