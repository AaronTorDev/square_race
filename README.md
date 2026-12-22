# square_race

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?logo=numpy&logoColor=white)
![Pymunk](https://img.shields.io/badge/Pymunk-6.8%2B-4B8BBE)
![Pygame-ce](https://img.shields.io/badge/Pygame--ce-2.5%2B-00A86B)
![FFmpeg](https://img.shields.io/badge/FFmpeg-H.264%20%2F%20yuv420p-007808?logo=ffmpeg&logoColor=white)
![JSON](https://img.shields.io/badge/Maps-JSON-000000?logo=json&logoColor=white)

`square_race` is a deterministic 2D physics racing simulator and headless vertical-video renderer. It simulates square racers through JSON-defined tile maps using Pymunk physics, then renders the race to a vertical H.264 MP4 through Pygame-ce surfaces piped directly into FFmpeg.

The project is designed for generating competitive racing videos from either hand-authored maps or procedural seed sweeps.

## Features

- Deterministic zero-gravity 2D racing physics powered by Pymunk.
- JSON tile-map format with solids, air, spawns, finish zones, breakables, gates, oscillating doors, and closing doors.
- Interactive map editor and live simulator through `tools/studio.py`.
- Headless seed scoring and filtering through `batch/score_seeds.py`.
- Batch MP4 rendering through `batch/queue_render.py`.
- Vertical video output, defaulting to `1080x1920` at `60 FPS`.
- Dynamic audio mixing with configurable fallback behavior.
- FFmpeg raw-frame piping for H.264/yuv420p MP4 output.

## Repository layout

```text
square_race/
├── assets/
│   └── audio/              # Audio configuration/assets
├── batch/
│   ├── queue_render.py     # Headless MP4 render queue CLI
│   └── score_seeds.py      # Seed evaluation/scoring CLI
├── engine/
│   ├── audio.py            # Dynamic audio mixing and muxing
│   ├── physics.py          # Deterministic race simulation
│   ├── renderer.py         # Offscreen renderer + FFmpeg writer
│   └── validator.py        # Map schema/connectivity validation
├── maps/
│   ├── arena_compact.json
│   ├── demo_track.json
│   └── test_map.json
├── tools/
│   └── studio.py           # Interactive editor/simulator
└── requirements.txt
```

## Requirements

### Python

Use a recent Python 3 version with `pip`.

Python dependencies:

```text
numpy>=1.26.0,<3.0.0
pymunk>=6.8.0,<7.0.0
pygame-ce>=2.5.0,<3.0.0
```

### FFmpeg

FFmpeg must be installed and available on `PATH` for MP4 export.

Verify it with:

```bash
ffmpeg -version
```

Common installation commands:

```bash
# Debian/Ubuntu
sudo apt update && sudo apt install ffmpeg

# macOS with Homebrew
brew install ffmpeg

# Windows with winget
winget install Gyan.FFmpeg
```

## Installation cheatsheet

```bash
git clone <repo-url> square_race
cd square_race

python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows PowerShell/CMD

python -m pip install --upgrade pip
pip install -r requirements.txt

ffmpeg -version
```

For headless environments, the batch renderer already sets:

```bash
SDL_VIDEODRIVER=dummy
PYGAME_HIDE_SUPPORT_PROMPT=1
```

If you run other Pygame entry points on a server without a display, export `SDL_VIDEODRIVER=dummy` first.

## Usage cheatsheet

### Open the interactive studio

```bash
python -m tools.studio
```

Open a specific map:

```bash
python -m tools.studio --map maps/demo_track.json
```

Use a different map directory:

```bash
python -m tools.studio --maps-dir maps
```

Useful studio shortcuts:

| Input | Action |
|---|---|
| `Ctrl+S` | Save map |
| `Space` | Toggle edit/simulation mode |
| `R` | Restart simulation |
| `P` | Pause/resume simulation |
| `N` | Step one simulation frame while paused |
| `G` | Randomize seed and restart |
| `1`–`0`, `O`, `X`, `I` | Select editor tools |
| Left mouse | Paint selected tile |
| Right mouse | Erase to air |

### Render one race to MP4

```bash
python -m batch.queue_render \
  --map maps/demo_track.json \
  --seed 12 \
  --out out/race_12.mp4
```

### Render multiple seeds

```bash
python -m batch.queue_render \
  --map maps/demo_track.json \
  --seeds "1-10" \
  --out-dir out
```

Mixed seed lists are supported:

```bash
python -m batch.queue_render \
  --map maps/demo_track.json \
  --seeds "3,7,10-15" \
  --out-dir out
```

### Score seeds before rendering

```bash
python -m batch.score_seeds \
  --map maps/demo_track.json \
  --seeds "1-500" \
  --top 25 \
  --format csv \
  --out out/top_seeds.csv
```

Render the best scored seeds:

```bash
python -m batch.queue_render \
  --map maps/demo_track.json \
  --from-scores out/top_seeds.csv \
  --top 10 \
  --out-dir out
```

JSON score output is also supported:

```bash
python -m batch.score_seeds \
  --map maps/demo_track.json \
  --seeds "1-500" \
  --random-sample 100 \
  --format json \
  --out out/top_seeds.json
```

## `queue_render.py` reference

Exactly one seed-selection mode is required: `--seed`, `--seeds`, or `--from-scores`.

| Option | Default | Description |
|---|---:|---|
| `--map` | required | Path to a JSON map |
| `--seed` | none | Render one seed |
| `--seeds` | none | Render a list/range such as `1-5` or `3,7,10-15` |
| `--from-scores` | none | Load seeds from a CSV/JSON score file |
| `--top` | none | Limit seeds loaded from `--from-scores` |
| `--out` | none | Output MP4 path for single-seed mode |
| `--out-dir` | `out` | Output directory for batch mode |
| `--width` | `1080` | Video width |
| `--height` | `1920` | Video height |
| `--fps` | `60` | Frames per second |
| `--substeps` | `4` | Physics substeps per rendered frame |
| `--crf` | `18` | H.264 quality; lower is higher quality/larger file |
| `--preset` | `medium` | `libx264` preset such as `fast`, `medium`, or `slow` |
| `--max-seconds` | `45.0` | Maximum simulated race time |
| `--grace-after-winner` | `3.0` | Extra simulated seconds after first finisher |
| `--end-hold` | `2.5` | Podium/end-screen hold duration |
| `--racers` | map spawns | Override racer count |
| `--speed` | engine default | Constant racer speed in px/s |
| `--audio-config` | `assets/audio/audio_config.json` | Dynamic audio config path |
| `--audio-fallback` | `synth` | `synth` or `silent` when audio files are missing |
| `--master-volume` | config value | Override master volume |
| `--no-audio` | false | Disable the MP4 audio track |

Example high-quality render:

```bash
python -m batch.queue_render \
  --map maps/arena_compact.json \
  --seed 42 \
  --out out/arena_42.mp4 \
  --crf 16 \
  --preset slow \
  --fps 60
```

Example silent render:

```bash
python -m batch.queue_render \
  --map maps/test_map.json \
  --seed 7 \
  --out out/test_7.mp4 \
  --no-audio
```

## `score_seeds.py` reference

| Option | Default | Description |
|---|---:|---|
| `--map` | required | Path to a JSON map |
| `--seeds` | required | Seed list/range |
| `--random-sample` | none | Deterministically sample N seeds |
| `--rng-seed` | `42` | Sampling RNG seed *(truncated in original file; verify remaining flags)* |
