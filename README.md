# TubeScribe

[![CI](https://github.com/Ranran-bagel/tubescribe/actions/workflows/ci.yml/badge.svg)](https://github.com/Ranran-bagel/tubescribe/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A privacy-first, local video transcription toolkit with subtitle-first extraction, multilingual speech recognition, and LLM-ready exports.**

Some videos can't be imported into tools like NotebookLM. TubeScribe turns them into clean, timestamped
text on your own machine — no API keys, no uploads, no cost.

```bash
tubescribe transcribe "https://www.youtube.com/watch?v=..." --language ja
```

## Features

- **Subtitle-first** — uses uploader-provided subtitles when they exist (instant, exact), and only falls back to Whisper when they don't. Sound-only cues such as `[Music]` or `(phone rings)` are dropped, so the text is ready for LLMs.
- **Fully local speech recognition** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on CPU, or [MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on the Apple Silicon GPU.
- **Automatic backend selection** — picks MLX on Apple Silicon when installed, otherwise faster-whisper.
- **Any source** — anything [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports, or local audio/video files.
- **Four export formats** — `md` (NotebookLM/LLM-friendly, includes the video description), `txt`, `srt`, `json`.
- **Coverage** — the Markdown header says how much of the video the subtitles (or, with Whisper, the detected speech) cover, when they start and the longest gap (e.g. *Subtitle coverage: 3% of 00:04:40 (7 subtitle cues), first subtitles at 00:04:28*), so you can tell at a glance that a video tells its story on screen.
- **MCP server** — Claude, Cursor and other AI clients can call TubeScribe directly: *"summarize this lecture: <URL>"* just works, no copy-pasting.
- **Live progress** in the terminal with [Rich](https://github.com/Textualize/rich), and streamed to AI clients over MCP.
- **Keyframes for what's on screen** — the clearest frame from each part of the video, tiled into one small contact sheet, so an AI can see slides, demos and on-screen text without the cost of many images. Times and file paths come back as text too, for clients that can't show images.

## Installation

Requires Python 3.11–3.13 (3.12 recommended).

```bash
# System tool: ffmpeg (audio decoding for MLX).
# deno, which yt-dlp needs for YouTube's JS challenges, is installed with the Python package.
brew install ffmpeg

git clone https://github.com/Ranran-bagel/tubescribe.git
cd tubescribe

poetry install              # faster-whisper backend (all platforms)
poetry install -E mlx       # + MLX GPU backend (Apple Silicon only, recommended on M-series Macs)
```

Run commands with `poetry run tubescribe ...`, or activate the environment first with `eval $(poetry env activate)`.

## Usage

```bash
# YouTube lecture in Japanese → outputs/<title>.md
tubescribe transcribe "https://www.youtube.com/watch?v=..." -l ja

# Higher accuracy, several formats, custom folder
tubescribe transcribe "URL" -m large-v3-turbo -f md -f srt -f json -o ./notes

# Local file
tubescribe transcribe lecture.mp4

# Ignore existing subtitles and always run Whisper
tubescribe transcribe "URL" --no-subs

# Keyframes + contact sheet → outputs/<title>_frames/ (then zoom into 2:30–3:50)
tubescribe frames "URL"
tubescribe frames "URL" --start 150 --end 230 -n 6
```

| Option | Default | Description |
| --- | --- | --- |
| `-l, --language` | auto-detect | Language code (`ja`, `en`, `zh`, ...). Also selects the subtitle track. |
| `-m, --model` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo` |
| `-b, --backend` | `auto` | `auto`, `faster-whisper`, `mlx` |
| `-f, --format` | `md` | `md`, `txt`, `srt`, `json` — repeat for several |
| `-o, --output` | `outputs/` | Output directory |
| `--subs / --no-subs` | `--subs` | Prefer existing subtitles |
| `--keep-audio` | off | Keep the downloaded audio in the output directory |

## Use from AI assistants (MCP)

TubeScribe ships an [MCP](https://modelcontextprotocol.io) server, so an AI assistant can fetch a
transcript itself and work with it right away:

> **You:** Summarize the key points of this lecture and make 5 review questions: https://youtube.com/watch?v=...
>
> **Claude:** *(calls `transcribe`)* Here are the key points...

Find the absolute path of the executable with `poetry run which tubescribe`, then register it.

**Claude Code**

```bash
claude mcp add tubescribe -- /ABSOLUTE/PATH/TO/tubescribe/.venv/bin/tubescribe mcp
```

**Claude Desktop** — add to `~/Library/Application Support/Claude/claude_desktop_config.json` and restart:

```json
{
  "mcpServers": {
    "tubescribe": {
      "command": "/ABSOLUTE/PATH/TO/tubescribe/.venv/bin/tubescribe",
      "args": ["mcp"]
    }
  }
}
```

**Codex** (CLI and desktop app) — add to `~/.codex/config.toml`:

```toml
[mcp_servers.tubescribe]
command = "/ABSOLUTE/PATH/TO/tubescribe/.venv/bin/tubescribe"
args = ["mcp"]
tool_timeout_sec = 600  # Whisper on a long video takes longer than the 60 s default
```

The same command works for Cursor and any other MCP client.

| Tool | What it does |
| --- | --- |
| `video_info(url)` | Title, channel, duration, description and available subtitle languages |
| `transcribe(source, language?, model?, use_subtitles?)` | Returns a timestamped Markdown transcript and saves a copy. When coverage is low, it starts with a ready-made `video_frames` call: 12 frames over the whole video, or over the gap when only one stretch is missing |
| `video_frames(source, max_frames?, start?, end?)` | Keyframes as one contact-sheet image, plus their times and saved file paths as text |

Transcripts are also saved to `~/TubeScribe/` (override with the `TUBESCRIBE_OUTPUT_DIR` env var).
Keyframes go to `<title>_frames/` there, and the low-resolution video they come from is cached in
`.videos/`, so looking closer at one part of a video doesn't download it again.

**Keeping image costs down.** `video_frames` splits the range into `max_frames` equal parts so the
whole video is covered, and takes one frame from the middle of each part's longest steady shot, so
frames don't land on transitions, title cards or a black intro. It skips blank frames, drops
near-duplicates and tiles everything into one image (384 px per frame). The server tells the AI to
read the transcript and description first and only ask for frames when they aren't enough. When
the transcript covers less than half the video or leaves a gap of a minute or more, `transcribe` says
so up front and hands the AI one `video_frames` call to make, so it looks where the transcript is
missing instead of guessing from a thin transcript.

### Choosing a model

| Model | Good for |
| --- | --- |
| `tiny`, `base` | Quick tests |
| `small` | Everyday lectures in common languages |
| `medium`, `large-v3-turbo` | Japanese, technical terms, noisy audio |
| `large-v3` | Maximum accuracy |

On Apple Silicon, `--backend mlx` with `large-v3-turbo` is a strong default: it runs on the GPU and
is far faster than the large models on CPU. Models download once on first use and are cached locally.

## How it works

```mermaid
flowchart LR
    A[Source] --> B{URL?}
    B -- no --> W[Whisper engine]
    B -- yes --> C[yt-dlp: metadata]
    C --> D{Uploaded subtitles<br>with speech?}
    D -- yes --> P[Parse WebVTT]
    D -- no --> E[Download audio] --> W
    W --> T[Transcript]
    P --> T
    T --> X[md / txt / srt / json]
    T --> M[MCP client]
```

Auto-generated YouTube captions are intentionally skipped: they lack punctuation and are usually
less accurate than Whisper, especially for Japanese and Chinese.

### Project layout

```
tubescribe/
├── cli.py          # Typer CLI + Rich progress
├── mcp_server.py   # MCP tools for AI assistants (async, progress streaming)
├── pipeline.py     # Orchestration: subtitles first, Whisper fallback — UI-free and reusable
├── downloader.py   # yt-dlp wrapper and WebVTT parser
├── transcriber.py  # Engine protocol + faster-whisper / MLX implementations
├── exporter.py     # Pure functions: Transcript → text formats
├── models.py       # Segment / Transcript dataclasses
├── config.py       # Options, enums, defaults
└── errors.py       # User-facing error type
```

Design notes:

- **Pluggable engines.** Backends implement a tiny `Engine` protocol, so adding another (e.g. whisper.cpp or a cloud API) means writing one class.
- **UI-free core.** `pipeline.run()` reports through callbacks; the CLI renders them with Rich, the MCP server forwards them as progress notifications. One pipeline, two front ends.
- **Async server, blocking work.** Whisper runs in a worker thread (`anyio.to_thread`) so the MCP event loop stays responsive; progress hops back to the loop via `anyio.from_thread`. A lock serializes jobs, and loaded models are cached between calls.
- **stdout discipline.** In stdio mode stdout *is* the protocol channel, so yt-dlp output is routed through a silent logger and nothing is ever printed.
- **Lazy heavy imports.** Model libraries load only when needed; the test suite runs in about a second without downloading any model. MCP tests go through a real in-memory MCP client, covering the protocol layer end to end.

## Development

```bash
poetry install
poetry run pytest
poetry run ruff check . && poetry run ruff format --check .
```

CI runs lint and tests on Ubuntu and macOS (Apple Silicon) for every push.

## Roadmap

- [x] Subtitle-first extraction with Whisper fallback
- [x] faster-whisper and MLX backends with auto-selection
- [x] Markdown / TXT / SRT / JSON export
- [x] MCP server so AI assistants can transcribe videos as a tool
- [ ] Long videos: chunked transcription, resume after failure, result caching
- [ ] Batch transcription (playlists, URL lists)
- [ ] Benchmarks: faster-whisper vs MLX speed and accuracy on Apple Silicon
- [ ] Web UI

## Responsible use

Only download and transcribe content you have the right to use, and respect each platform's terms
of service. TubeScribe processes everything locally and sends nothing to third-party services.

## License

[MIT](LICENSE)
