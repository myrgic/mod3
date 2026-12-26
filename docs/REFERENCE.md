# Mod³ reference

Details behind the [README](../README.md): backends and their settings, and what each module does.

## Compute backends

The backend is chosen at runtime by `MOD3_BACKEND=auto|mlx|cpu` (default `auto`: `mlx` on macOS, `cpu` everywhere else).

| | `mlx` (Apple Silicon) | `cpu` (Linux / WSL / Windows) |
|---|---|---|
| TTS | mlx-audio: Kokoro, Voxtral, Chatterbox, Spark | Kokoro via [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) (onnxruntime, CPU) |
| STT | mlx-whisper | faster-whisper (CTranslate2, int8) |
| VAD | silero | silero (unchanged) |

On the `cpu` backend the MLX-only engines (`voxtral`, `chatterbox`, `chatterbox-turbo`, `spark`, and any cloned-voice
profile on them) report `"available": false` in `GET /v1/voices` and `"unavailable"` in `GET /v1/health`, and a request
for one returns HTTP 400 `{"reason": "engine_unavailable_on_backend"}` immediately (nothing is loaded, nothing hangs).
Install with `requirements-cpu.txt`. Knobs: `MOD3_KOKORO_ONNX_MODEL` / `MOD3_KOKORO_ONNX_VOICES` / `MOD3_KOKORO_ONNX_REPO`
(default `onnx-community/Kokoro-82M-v1.0-ONNX` from the HF cache), `MOD3_STT_CPU_MODEL` (default `small`, ~1 s for a 2 s utterance on 12 cores;
`deepdml/faster-whisper-large-v3-turbo-ct2` is ~4 s), `MOD3_STT_CPU_SMALL_MODEL`, `MOD3_STT_COMPUTE_TYPE`, `MOD3_STT_DEVICE`.

## How it behaves

- **Non-blocking speech** -- `speak()` returns immediately with a job ID. Audio plays in the background. The agent writes code while it talks.
- **Queue-aware output** -- Every `speak()` return includes queue position, estimated wait time, and active job state. The agent knows what's playing without making a separate status call.
- **Barge-in detection** -- VAD (voice activity detection) monitors the microphone. If the user starts talking, playback stops and the agent is notified. No talking over people.
- **Turn-taking** -- Bidirectional awareness of who's speaking. The agent can check user state before deciding to speak or wait.
- **Multi-model routing** -- Four TTS engines behind one interface. Voice name determines which engine handles the request.
- **Voice profile registry** -- Cloned voices are stored as named profiles under `~/.mod3/voices/` and addressable as first-class voice IDs alongside built-in engine presets.
- **Continuous open-mic** -- Always-on VAD with auto-start barge-in and tunable endpointing; Whisper STT uses multi-strategy deduplication (Z-function, sentence-level, N-way) to eliminate phrase doubling.
- **Adaptive buffering** -- Two-loop pre-playback buffer: feedforward sizing from chunk-deficit telemetry (and an optional LMS-contention probe) at job start, feedback growth on drain starvation mid-utterance. Gapless playback under normal load, graceful degradation under GPU contention.
- **Structured metrics** -- Every call returns TTFA, RTF, per-chunk timing, buffer health, underrun counts, and memory usage. The agent can diagnose its own audio quality.
- **Observability** -- Per-phase wall-time instrumentation and W3C traceparent propagation through `CogOSProvider`; trace IDs flow from inbound request to every pipeline phase.

## Modules

- **`server.py`** -- MCP tool definitions, multi-model registry, sentence chunking, non-blocking job management, queue-aware returns
- **`http_api.py`** -- FastAPI HTTP server; mounts the HTTP-MCP transport at `/mcp`, the ACP WebSocket endpoint at `/ws/acp`, and per-session audio at `/ws/audio/{session_id}`; implements ACP `session/list`, `session/load`, `session/resume`, and `authenticate`
- **`channels.py`** -- `ChannelMode` enum (passthrough / transcribe / agent) and composable directed-acyclic stage graph; pipeline stages are wired at startup from registered `@register_stage` classes
- **`inbound.py`** -- Intentional pipeline stages (VAD, STT, intent classification) as `@register_stage`-decorated classes; consumed by the channel stage graph
- **`bus.py`** -- Session-aware event bus; sessions are first-class, per-session routing replaces broadcast fan-out (ADR-082)
- **`bus_bridge.py`** -- SSE bridge that forwards CogOS kernel events (identity projection, voice config) to connected dashboard and channel clients
- **`seats.py`** -- Seat registration and identity claim management; `register_session` emits `presence.started` with `iss`/`sub` pairs for both user and agent identities
- **`identity_projection_handler.py`** -- Handles incoming CogOS identity-projection events; updates active seat voice config from `IdentityVoiceProfile`
- **`adaptive_player.py`** -- Callback-based audio playback with EMA arrival rate tracking, adaptive startup threshold, and structured metrics collection
- **`voice_profiles.py`** / **`voice_profile_io.py`** / **`voice_profile_schema.py`** -- Voice profile registry and schema; cloned voices stored under `~/.mod3/voices/` addressable as first-class voice IDs; `IdentityVoiceProfile` schema mirrors the CogOS identity CRD for voice config received via projection events
- **`chat_flow_log.py`** -- Structured turn lifecycle log with per-phase wall-time instrumentation and W3C traceparent propagation
- **`dashboard/`** -- Three-column browser dashboard: sessions sidebar, main chat panel, and Settings / Traces / Debug side panel with hierarchical span tree

The adaptive player is model-agnostic. Any TTS engine that produces audio chunks feeds the same pipeline.
