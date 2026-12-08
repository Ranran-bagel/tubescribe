# TubeScribe

[![CI](https://github.com/YOUR_USERNAME/tubescribe/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/tubescribe/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A privacy-first, local video transcription toolkit with subtitle-first extraction, multilingual speech recognition, and LLM-ready exports.**

Some videos can't be imported into tools like NotebookLM. TubeScribe turns them into clean, timestamped
text on your own machine — no API keys, no uploads, no cost.

```bash
tubescribe transcribe "https://www.youtube.com/watch?v=..." --language ja
```

## Features

- **Subtitle-first** — uses uploader-provided subtitles when they exist (instant, exact), and only falls back to Whisper when they don't.
- **Fully local speech recognition** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on CPU, or [MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on the Apple Silicon GPU.
- **Automatic backend selection** — picks MLX on Apple Silicon when installed, otherwise faster-whisper.
- **Any source** — anything [yt-dlp](https://github.com/yt-dlp/yt-dlp) supports, or local audio/video files.
- **Four export formats** — `md` (NotebookLM/LLM-friendly), `txt`, `srt`, `json`.
- **Live progress** in the terminal with [Rich](https://github.com/Textualize/rich).

## Installation

Requires Python 3.10–3.13 (3.12 recommended).

```bash
# System tools: ffmpeg (audio decoding for MLX), deno (yt-dlp uses it for YouTube's JS challenges)
brew install ffmpeg deno

git clone https://github.com/YOUR_USERNAME/tubescribe.git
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
    C --> D{Uploaded subtitles?}
    D -- yes --> P[Parse WebVTT]
    D -- no --> E[Download audio] --> W
    W --> T[Transcript]
    P --> T
    T --> X[md / txt / srt / json]
```

Auto-generated YouTube captions are intentionally skipped: they lack punctuation and are usually
less accurate than Whisper, especially for Japanese and Chinese.

### Project layout

```
tubescribe/
├── cli.py          # Typer CLI + Rich progress (the only UI code)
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
- **UI-free core.** `pipeline.run()` reports through callbacks, so the same code can power a web UI or an MCP server.
- **Lazy heavy imports.** Model libraries load only when needed; the test suite runs in about a second without downloading any model.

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
- [ ] Batch transcription (playlists, URL lists) and result caching
- [ ] LLM summaries and key-point extraction
- [ ] MCP server so AI agents can transcribe videos as a tool
- [ ] Web UI

## Responsible use

Only download and transcribe content you have the right to use, and respect each platform's terms
of service. TubeScribe processes everything locally and sends nothing to third-party services.

## License

[MIT](LICENSE)
