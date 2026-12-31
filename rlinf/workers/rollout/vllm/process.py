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

"""Spawn the vLLM HTTP frontend in the rollout worker's environment."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import socket
import threading
import time
from ipaddress import IPv4Address, IPv6Address, ip_address
from typing import Any

import psutil
import requests

from rlinf.utils.http_client import no_proxy_env


def _format_http_authority(address: IPv4Address | IPv6Address) -> str:
    return f"[{address}]" if address.version == 6 else str(address)


def _resolve_control_address(
    bind_address: IPv4Address | IPv6Address,
) -> IPv4Address | IPv6Address:
    """Return the local loopback address used to reach ``bind_address``."""
    if bind_address.is_unspecified:
        return (
            ip_address("::1") if bind_address.version == 6 else ip_address("127.0.0.1")
        )
    return bind_address


def _watch_parent(parent_pid: int) -> None:
    # Ray can kill the owning worker without running its shutdown hook.
    while os.getppid() == parent_pid:
        time.sleep(1)
    os.killpg(os.getpgrp(), signal.SIGKILL)


def _configure_server_env(engine_keep_alive_s: int) -> None:
    # The frontend creates its own distributed group on the assigned GPU.
    for key in (
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
    ):
        os.environ.pop(key, None)
    os.environ["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"] = str(engine_keep_alive_s)
    os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    os.environ.pop("VLLM_ALLOW_INSECURE_SERIALIZATION", None)


def _run_vllm_server(
    server_args: dict[str, Any], parent_pid: int, engine_keep_alive_s: int
) -> None:
    os.setpgrp()
    threading.Thread(target=_watch_parent, args=(parent_pid,), daemon=True).start()
    _configure_server_env(engine_keep_alive_s)
    with no_proxy_env():
        import uvloop
        from vllm.entrypoints.common.cli_args import (
            make_arg_parser,
            validate_parsed_serve_args,
        )
        from vllm.entrypoints.common.startup import cli_env_setup
        from vllm.entrypoints.launchers.api_server.entry import run_server
        from vllm.logger import configure_logging_from_args
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        cli_env_setup()
        parser = make_arg_parser(FlexibleArgumentParser())
        parser.set_defaults(**server_args)
        args = parser.parse_args([])
        configure_logging_from_args(args)
        validate_parsed_serve_args(args)
        # Only the TCP peer may identify a control request.
        uvloop.run(run_server(args, proxy_headers=False))


class VLLMServerProcess:
    """Own the local frontend, its engine processes, and its loopback control client."""

    def __init__(
        self,
        server_args: dict[str, Any],
        port: int,
        *,
        engine_keep_alive_s: int,
        bind_host: str = "127.0.0.1",
        advertise_host: str | None = None,
    ) -> None:
        bind_address = ip_address(bind_host)
        advertise_address = (
            ip_address(advertise_host) if advertise_host is not None else bind_address
        )
        control_address = _resolve_control_address(bind_address)
        self._server_args = dict(server_args, host=str(bind_address), port=port)
        self._engine_keep_alive_s = engine_keep_alive_s
        self._family = socket.AF_INET6 if bind_address.version == 6 else socket.AF_INET
        self.base_url = f"http://{_format_http_authority(advertise_address)}:{port}"
        self.control_url = f"http://{_format_http_authority(control_address)}:{port}"
        self._http = requests.Session()
        self._http.trust_env = False
        self._proc: mp.Process | None = None

    def start(self) -> None:
        """Spawn a server and wait until its own HTTP endpoint is healthy."""
        if self._proc is not None:
            raise RuntimeError(f"vLLM already started at {self.base_url}")
        with socket.socket(self._family) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((self._server_args["host"], self._server_args["port"]))
            probe.listen(1)
        # vLLM starts its own ready timer after frontend setup. Allow that
        # full window (600s by default) plus time to spawn and serve HTTP.
        timeout_s = int(os.environ.get("VLLM_ENGINE_READY_TIMEOUT_S", "600")) + 300
        proc = mp.get_context("spawn").Process(
            target=_run_vllm_server,
            args=(self._server_args, os.getpid(), self._engine_keep_alive_s),
            daemon=False,
        )
        proc.start()
        self._proc = proc
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if not proc.is_alive():
                    raise RuntimeError(
                        f"vLLM at {self.base_url} exited during startup (code {proc.exitcode})"
                    )
                if self.is_alive():
                    return
                time.sleep(1)
            raise TimeoutError(
                f"vLLM at {self.base_url} was not ready after {timeout_s}s"
            )
        except BaseException:
            self.stop()
            raise

    def is_alive(self) -> bool:
        """Require the listening socket to belong to our own process group."""
        proc = self._proc
        if proc is None or not proc.is_alive():
            return False
        try:
            if (
                self._http.get(f"{self.control_url}/health", timeout=2).status_code
                != 200
            ):
                return False
        except requests.RequestException:
            return False
        # Never send control commands to an unrelated process that won the port race.
        target = (self._server_args["host"], self._server_args["port"])
        try:
            leader = psutil.Process(proc.pid)
            members = [leader, *leader.children(recursive=True)]
        except psutil.Error:
            return False
        for member in members:
            try:
                if os.getpgid(member.pid) != proc.pid:
                    continue
                for conn in member.net_connections(kind="tcp"):
                    if conn.status == psutil.CONN_LISTEN and conn.laddr == target:
                        return True
            except (psutil.Error, ProcessLookupError, PermissionError):
                continue
        return False

    def control(self, path: str, **params: str) -> None:
        """Pause or resume the local generation scheduler."""
        self._http.post(
            self.control_url + path, params=params, timeout=120
        ).raise_for_status()

    def init_weight_sync(
        self,
        init_info: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> None:
        """Initialize the RLinf weight-sync engine on every TP/PP worker."""
        self._http.post(
            f"{self.control_url}/init_weight_transfer_engine",
            json={"init_info": init_info},
            timeout=timeout,
        ).raise_for_status()

    def run_weight_update(
        self,
        update_info: dict[str, Any],
        *,
        weight_version: str,
        timeout: float | None = None,
    ) -> None:
        """Execute vLLM's start -> update -> finish weight-update lifecycle."""
        self._http.post(
            f"{self.control_url}/start_weight_update",
            json={},
            timeout=timeout,
        ).raise_for_status()
        # GPUWorker.update_weights ends the active session internally on error,
        # so let failures propagate directly without calling /finish_weight_update.
        self._http.post(
            f"{self.control_url}/update_weights",
            json={"update_info": update_info},
            timeout=timeout,
        ).raise_for_status()
        self._http.post(
            f"{self.control_url}/finish_weight_update",
            json={"weight_version": weight_version},
            timeout=timeout,
        ).raise_for_status()

    def shutdown_weight_sync(self, *, timeout: float | None = 10.0) -> None:
        """Unregister child RLinf sync workers and release their connections."""
        self._http.post(
            f"{self.control_url}/shutdown_weight_transfer_engine",
            json={},
            timeout=timeout,
        ).raise_for_status()

    def weight_info(self) -> dict[str, Any]:
        """Read the version actually loaded on this server."""
        response = self._http.get(f"{self.control_url}/weight_info", timeout=10)
        response.raise_for_status()
        return response.json()

    def stop(self) -> None:
        """Stop the entire server group even if its leader already exited."""
        proc, self._proc = self._proc, None
        try:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    # The child may still be starting, before os.setpgrp().
                    if proc.is_alive():
                        proc.terminate()
                proc.join(timeout=10)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    if proc.is_alive():
                        proc.kill()
                proc.join(timeout=5)
        finally:
            self._http.close()
