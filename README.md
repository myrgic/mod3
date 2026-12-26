# Mod³

[![CI](https://github.com/myrgic/mod3/actions/workflows/ci.yml/badge.svg)](https://github.com/myrgic/mod3/actions/workflows/ci.yml)

**Give your AI agent a voice.**

Mod³ is a small local server that lets Claude Code, Cursor or any other MCP client speak
out loud and listen back. `speak()` returns at once, so the agent goes on working while
it talks. If you start talking, it stops.

Speech runs on your own machine, with models downloaded on first use.

## Quick start

On a Mac with Apple Silicon, with [Homebrew](https://brew.sh) and Python 3.12 or newer:

```bash
git clone https://github.com/myrgic/mod3.git
cd mod3
./setup.sh
.venv/bin/python server.py --http
```

Then point your MCP client at it:

```bash
claude mcp add --transport http mod3 http://localhost:7860/mcp
```

or, in an `.mcp.json`:

```json
{
  "mcpServers": {
    "mod3": { "type": "http", "url": "http://localhost:7860/mcp" }
  }
}
```

Ask the agent to say something. There is also a dashboard, with chat, settings and
traces, at `http://localhost:7860/dashboard`.

### Linux, WSL and Windows

These run on the CPU, with Kokoro for speech and faster-whisper for listening:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-cpu.txt \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
.venv/bin/python server.py --http
```

To play sound from the server itself, also install PortAudio (`libportaudio2`) and the
`sounddevice` package. The backend is chosen for you; `MOD3_BACKEND=mlx` or `cpu`
overrides it.

## Voices

| Engine | Size | First sound | What you can shape | Runs on |
|---|---|---|---|---|
| **Kokoro** | 82M | about 60 ms | speed, emphasis (ALL CAPS), pacing (punctuation) | Mac, CPU |
| **Chatterbox** | about 1B | about 60 ms | emotion, voice cloning | Mac |
| **Voxtral** | 4B | about 500 ms | 20 presets, several languages | Mac |
| **Spark** | 0.5B | about 1 s | pitch, speed, gender | Mac |

The voice you name picks the engine. The default is Kokoro's `bm_lewis` at 1.25× speed.
Cloned voices are kept in `~/.mod3/voices/` and used by name like the rest.

```
speak("Hello world")
speak("Hello world", voice="am_michael", speed=1.4)       # Kokoro
speak("Hello world", voice="casual_male")                 # Voxtral
speak("Hello world", voice="chatterbox", emotion=0.8)     # Chatterbox
```

## Tools for the agent

| Tool | What it does |
|---|---|
| `speak` | Say something. Returns a job id, the queue and the expected wait. |
| `output` | One call for sound, a dashboard message, or both. |
| `stop` | Stop talking now. |
| `speech_status` | What is playing, or how the last job went. |
| `await_voice_input` | Wait for the person to say something. |
| `vad_check` | Tell whether an audio file has speech in it. |
| `list_voices`, `set_output_device`, `diagnostics` | See and change the setup. |
| `register_session`, `set_session_voice`, `list_sessions`, `deregister_session` | Give each of several agents its own voice and queue. |
| `send_text`, `mod3_dashboard_post` | Write to the dashboard's chat. |

[The voice skill](skills/voice/SKILL.md) teaches an agent when to speak and when to
write. In short: speak what is passing, write what should last.

## More

- [CHANNELS.md](CHANNELS.md): attach Mod³ to a running Claude Code session, so typed
  dashboard messages and speech are one conversation. It uses a Claude Code research
  preview.
- [ARCHITECTURE.md](ARCHITECTURE.md): how the pieces fit.
- [docs/REFERENCE.md](docs/REFERENCE.md): backends, settings and modules.
- [CHANGELOG.md](CHANGELOG.md): what changed.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to work on it.

Running it over stdio still works but is
[on its way out](https://github.com/myrgic/mod3/issues/11): each client then starts its
own server and loads the models again.

Mod³ works by itself. With [CogOS](https://github.com/myrgic/cogos), it is the kernel's
voice.

## License

[MIT](LICENSE)
