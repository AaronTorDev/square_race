from __future__ import annotations

import os

# Debe establecerse ANTES de importar pygame en cualquier módulo.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import argparse
import csv
import json
from pathlib import Path
import sys
import time

from batch.score_seeds import parse_seed_spec
from engine.physics import DEFAULT_SUBSTEPS_PER_FRAME, PhysicsConfig
from engine.renderer import RenderConfig, render_race_to_mp4
from engine.validator import MapValidationError, load_and_validate_map


def _load_seeds_from_file(path_str: str, top: int | None) -> list[int]:
    path = Path(path_str)
    if not path.is_file():
        raise ValueError(f"No se encontró el archivo de scores: {path}")

    seeds: list[int] = []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("El archivo JSON de scores debe contener una lista.")
        for entry in data:
            if isinstance(entry, dict) and "seed" in entry:
                seeds.append(int(entry["seed"]))
    else:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "seed" not in reader.fieldnames:
                raise ValueError("El CSV de scores debe contener una columna 'seed'.")
            for row in reader:
                if row.get("seed"):
                    seeds.append(int(row["seed"]))

    if top is not None and top > 0:
        seeds = seeds[:top]
    if not seeds:
        raise ValueError(f"No se encontraron seeds en {path}")
    return seeds


def _resolve_jobs(args: argparse.Namespace) -> list[tuple[int, Path]]:
    mode_count = sum(
        1 for x in (args.seed is not None, bool(args.seeds), bool(args.from_scores)) if x
    )
    if mode_count != 1:
        raise ValueError("Indica exactamente una opción: --seed, --seeds o --from-scores.")

    if args.seed is not None:
        out_path = Path(args.out) if args.out else Path(args.out_dir) / f"race_{args.seed}.mp4"
        return [(args.seed, out_path)]

    if args.out:
        raise ValueError("Usa --out-dir (no --out) cuando renderizas múltiples seeds.")

    seed_list = (
        parse_seed_spec(args.seeds)
        if args.seeds
        else _load_seeds_from_file(args.from_scores, args.top)
    )
    out_dir = Path(args.out_dir)
    return [(s, out_dir / f"race_{s}.mp4") for s in seed_list]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Renderiza carreras de square_race a .mp4 en modo headless (sin ventana)."
    )
    parser.add_argument("--map", required=True, help="Ruta al archivo JSON del mapa.")
    parser.add_argument("--seed", type=int, default=None, help="Seed única a renderizar.")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Lista o rango de seeds para lote (ej: '12,17,24' o '1-5').",
    )
    parser.add_argument(
        "--from-scores",
        default=None,
        help="Archivo CSV o JSON generado por batch.score_seeds.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=None,
        help="Con --from-scores, renderiza solo las primeras N seeds.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Ruta de salida .mp4 (solo para modo --seed único).",
    )
    parser.add_argument(
        "--out-dir",
        default="out",
        help="Carpeta de salida para lotes (por defecto: out).",
    )
    parser.add_argument("--width", type=int, default=1080, help="Ancho del video (def: 1080).")
    parser.add_argument("--height", type=int, default=1920, help="Alto del video (def: 1920).")
    parser.add_argument("--fps", type=int, default=60, help="Frames por segundo (def: 60).")
    parser.add_argument(
        "--substeps",
        type=int,
        default=DEFAULT_SUBSTEPS_PER_FRAME,
        help="Substeps de física por frame (def: 4 -> dt=1/240 a 60 fps).",
    )
    parser.add_argument("--crf", type=int, default=18, help="Calidad H.264 CRF (def: 18).")
    parser.add_argument(
        "--preset",
        default="medium",
        help="Preset de libx264 (ej: fast, medium, slow).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=45.0,
        help="Tiempo máximo simulado por carrera.",
    )
    parser.add_argument(
        "--grace-after-winner",
        type=float,
        default=3.0,
        help="Segundos simulados extra tras el primer corredor en meta.",
    )
    parser.add_argument(
        "--end-hold",
        type=float,
        default=2.5,
        help="Segundos de pantalla de podio al final del video.",
    )
    parser.add_argument(
        "--racers",
        type=int,
        default=None,
        help="Sobrescribe la cantidad de corredores.",
    )

    ## Audio flags on ArgumentParser
    parser.add_argument(
        "--audio-config",
        default="assets/audio/audio_config.json",
        help="Ruta al archivo JSON de configuración dinámica de audio.",
    )
    parser.add_argument(
        "--audio-fallback",
        choices=("synth", "silent"),
        default="synth",
        help="Qué usar si faltan archivos de audio: 'synth' (procedural) o 'silent'.",
    )
    parser.add_argument(
        "--master-volume",
        type=float,
        default=None,
        help="Sobrescribe el volumen maestro (ej: 0.85).",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Desactiva la pista de audio en el MP4.",
    )
    parser.add_argument(
    "--speed",
    type=float,
    default=None,
    help="Rapidez constante de los cubos en px/s (def: 560).",
    )


    args = parser.parse_args(argv)

    try:
        vmap = load_and_validate_map(args.map)
        jobs = _resolve_jobs(args)
    except (MapValidationError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    render_cfg = RenderConfig(
        width=args.width,
        height=args.height,
        fps=args.fps,
        substeps_per_frame=args.substeps,
        crf=args.crf,
        preset=args.preset,
        audio_enabled=not args.no_audio,
        audio_config_path=args.audio_config,
        audio_fallback=args.audio_fallback,
        master_volume=args.master_volume,
    )
    # OLD 
    # phys_cfg = PhysicsConfig(num_racers=args.racers)

    # NEW

    phys_kwargs = {"num_racers": args.racers}
    if args.speed is not None:
        phys_kwargs["target_speed"] = args.speed
    phys_cfg = PhysicsConfig(**phys_kwargs)

    total = len(jobs)
    for idx, (seed, out_path) in enumerate(jobs, start=1):
        print(f"[{idx}/{total}] Renderizando seed={seed} -> {out_path} ...")
        t0 = time.perf_counter()
        try:
            summary, frames = render_race_to_mp4(
                validated_map=vmap,
                seed=seed,
                output_path=out_path,
                render_config=render_cfg,
                physics_config=phys_cfg,
                max_seconds=args.max_seconds,
                grace_after_winner=args.grace_after_winner,
                end_hold_seconds=args.end_hold,
            )
        except Exception as exc:
            print(f"[ERROR] Falló seed={seed}: {exc}", file=sys.stderr)
            return 1

        elapsed = time.perf_counter() - t0
        size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.exists() else 0.0
        eff_fps = frames / max(0.001, elapsed)
        print(
            f"      [OK] {frames} frames | sim={summary.duration_seconds:.2f}s | "
            f"ganador={summary.winner_name or 'N/A'} | cambios_lider={summary.lead_changes} | "
            f"{size_mb:.2f} MB en {elapsed:.1f}s ({eff_fps:.1f} fps)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
