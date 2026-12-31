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

"""vLLM HTTP route allowlist for :class:`PeerWhitelistMiddleware`."""

from __future__ import annotations

from typing import Any

from rlinf.workers.rollout.peer_whitelist import PeerWhitelistMiddleware

# Remote peers (such as SessionServerWorker on another node) may only invoke
# generation and liveness probes; pause/resume and weight-sync routes stay
# restricted to loopback (127.0.0.1 / ::1).
VLLM_WHITELISTED_PATHS = frozenset({"/v1/completions", "/health"})


class VLLMPeerWhitelist(PeerWhitelistMiddleware):
    """ASGI middleware exposing only inference and health routes off-host."""

    def __init__(self, app: Any) -> None:
        super().__init__(app, allowed_paths=VLLM_WHITELISTED_PATHS)
