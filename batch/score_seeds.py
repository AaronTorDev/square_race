from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
import random
import sys

from engine.physics import ColliderShape, PhysicsConfig, RacePhysics, RaceSummary
from engine.validator import MapValidationError, load_and_validate_map


@dataclass(frozen=True)
class SeedScore:
    """Resultado puntuado de una seed adaptado a física de rebote sin gravedad."""

    seed: int
    score: float
    completed: bool
    all_finished: bool
    duration_seconds: float
    winner_name: str
    lead_changes: int
    rank_swaps: int
    total_bounces: int
    wall_bounces: int
    block_bounces: int
    racer_bounces: int
    bounce_rate: float
    blocks_broken: int
    gates_opened: int
    total_gates: int
    finish_spread_seconds: float
    progress_ratio: float
    avg_revisit_ratio: float
    max_revisit_ratio: float
    looping_racers: int
    axis_corrections: int
    max_stall_seconds: float
    stuck_racers: int
    finished_count: int
    total_racers: int
    launch_angles: str


def parse_seed_spec(spec: str) -> list[int]:
    """Convierte especificaciones como '1-50' o '3,7,10-15' en lista de enteros."""
    seeds: list[int] = []
    seen: set[int] = set()

    for chunk in spec.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            if (
                len(bounds) != 2
                or not bounds[0].strip().isdigit()
                or not bounds[1].strip().isdigit()
            ):
                raise ValueError(f"Rango de seeds inválido: '{part}'")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start > end:
                raise ValueError(f"Rango invertido en seeds: '{part}' ({start} > {end})")
            for s in range(start, end + 1):
                if s not in seen:
                    seen.add(s)
                    seeds.append(s)
        else:
            if not part.isdigit():
                raise ValueError(f"Seed inválida: '{part}'")
            val = int(part)
            if val not in seen:
                seen.add(val)
                seeds.append(val)

    if not seeds:
        raise ValueError("No se proporcionaron seeds válidas.")
    return seeds


def compute_interest_score(
    summary: RaceSummary,
    min_duration: float = 8.0,
    ideal_duration: float = 20.0,
    max_duration: float = 45.0,
) -> float:
    """Puntúa carreras sin gravedad priorizando rebotes dinámicos, adelantamientos y cero bucles."""
    score = 0.0

    if not summary.completed:
        score -= 60.0
        score += summary.progress_ratio * 22.0
    else:
        score += 24.0
        finish_ratio = summary.finished_count / max(1, summary.total_racers)
        score += finish_ratio * 12.0

    d = summary.duration_seconds
    if d < min_duration:
        score -= (min_duration - d) * 3.0
    elif d <= ideal_duration:
        span = max(1.0, ideal_duration - min_duration)
        score += 18.0 * ((d - min_duration) / span)
    elif d <= max_duration:
        span = max(1.0, max_duration - ideal_duration)
        score += 18.0 * (1.0 - 0.55 * ((d - ideal_duration) / span))
    else:
        score -= (d - max_duration) * 2.0

    score += min(summary.lead_changes, 10) * 6.5
    score += min(summary.rank_swaps, 24) * 1.35

    if summary.finished_count >= 2:
        spread = summary.finish_spread_seconds
        if spread <= 1.2:
            score += 14.0
        elif spread <= 2.8:
            score += 9.0
        elif spread <= 5.0:
            score += 4.5

    rate_per_racer = summary.bounce_rate / max(1, summary.total_racers)
    if 1.0 <= rate_per_racer <= 6.0:
        score += 12.0
    elif rate_per_racer < 1.0:
        score += rate_per_racer * 8.0
    else:
        score += max(0.0, 12.0 - (rate_per_racer - 6.0) * 2.2)

    score += min(summary.racer_bounces, 24) * 0.45
    score += min(summary.blocks_broken, 30) * 0.6
    if summary.total_gates > 0:
        score += (summary.gates_opened / summary.total_gates) * 10.0

    score -= summary.stuck_racers * 22.0
    score -= summary.looping_racers * 18.0
    if summary.avg_revisit_ratio > 0.78:
        score -= (summary.avg_revisit_ratio - 0.78) * 35.0
    if summary.max_stall_seconds > 6.0:
        score -= (summary.max_stall_seconds - 6.0) * 2.5

    return round(score, 2)


def _format_csv(rows: list[SeedScore]) -> str:
    if not rows:
        return ""
    buf = io.StringIO()
    fieldnames = list(asdict(rows[0]).keys())
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evalúa rangos de seeds en modo headless para física sin gravedad y rebotes."
    )
    parser.add_argument("--map", required=True, help="Ruta al archivo JSON del mapa.")
    parser.add_argument(
        "--seeds",
        required=True,
        help="Rango o lista de seeds (ej: '1-100' o '3,12,20-30').",
    )
    parser.add_argument(
        "--random-sample",
        type=int,
        default=None,
        help="Muestrea N seeds aleatorias deterministas dentro del rango indicado.",
    )
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=42,
        help="Semilla para --random-sample (def: 42).",
    )
    parser.add_argument(
        "--format",
        choices=("csv", "json"),
        default="csv",
        help="Formato de salida (por defecto: csv).",
    )
    parser.add_argument("--out", help="Archivo opcional donde guardar el resultado.")
    parser.add_argument("--top", type=int, help="Limitar la salida a las N mejores seeds.")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=60.0,
        help="Tiempo máximo simulado por carrera en segundos (def: 60).",
    )
    parser.add_argument(
        "--grace-after-winner",
        type=float,
        default=3.0,
        help="Segundos extra tras cruzar el primer corredor.",
    )
    parser.add_argument(
        "--stall-threshold",
        type=float,
        default=8.0,
        help="Segundos sin avanzar en Y ni golpear bloques para marcar atascado (def: 8).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Rapidez constante de los corredores en px/s (def: 560).",
    )
    parser.add_argument(
        "--collider",
        choices=("circle", "square"),
        default="circle",
        help="Forma física del colisionador (def: circle).",
    )
    parser.add_argument(
        "--racers",
        type=int,
        default=None,
        help="Sobrescribe el número de corredores (por defecto: cantidad de spawns S).",
    )
    parser.add_argument(
        "--exclude-stuck",
        action="store_true",
        help="Filtra carreras incompletas, atascadas o con corredores en bucle real.",
    )
    parser.add_argument(
        "--min-lead-changes",
        type=int,
        default=0,
        help="Filtra semillas con menos de N cambios de líder.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Filtra semillas con puntaje inferior al indicado.",
    )
    args = parser.parse_args(argv)

    try:
        vmap = load_and_validate_map(args.map)
        seed_list = parse_seed_spec(args.seeds)
    except (MapValidationError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.random_sample is not None and 0 < args.random_sample < len(seed_list):
        sampler = random.Random(args.rng_seed)
        seed_list = sorted(sampler.sample(seed_list, args.random_sample))

    collider_shape: ColliderShape = args.collider
    phys_kwargs: dict = {
        "num_racers": args.racers,
        "collider_shape": collider_shape,
    }
    if args.speed is not None:
        if args.speed <= 0.0:
            print("[ERROR] --speed debe ser > 0.", file=sys.stderr)
            return 1
        phys_kwargs["target_speed"] = args.speed

    phys_cfg = PhysicsConfig(**phys_kwargs)
    all_scored: list[SeedScore] = []
    results: list[SeedScore] = []

    completed_cnt = 0
    stuck_cnt = 0
    loop_cnt = 0
    low_lead_cnt = 0

    for seed in seed_list:
        physics = RacePhysics(vmap, seed=seed, config=phys_cfg)
        summary = physics.run_headless(
            max_seconds=args.max_seconds,
            grace_after_winner=args.grace_after_winner,
            stall_threshold_seconds=args.stall_threshold,
        )

        score = compute_interest_score(summary)
        angles_str = "|".join(f"{a:.1f}" for a in summary.launch_angles_deg)
        row = SeedScore(
            seed=seed,
            score=score,
            completed=summary.completed,
            all_finished=summary.all_finished,
            duration_seconds=summary.duration_seconds,
            winner_name=summary.winner_name or "NONE",
            lead_changes=summary.lead_changes,
            rank_swaps=summary.rank_swaps,
            total_bounces=summary.total_bounces,
            wall_bounces=summary.wall_bounces,
            block_bounces=summary.block_bounces,
            racer_bounces=summary.racer_bounces,
            bounce_rate=summary.bounce_rate,
            blocks_broken=summary.blocks_broken,
            gates_opened=summary.gates_opened,
            total_gates=summary.total_gates,
            finish_spread_seconds=summary.finish_spread_seconds,
            progress_ratio=summary.progress_ratio,
            avg_revisit_ratio=summary.avg_revisit_ratio,
            max_revisit_ratio=summary.max_revisit_ratio,
            looping_racers=summary.looping_racers,
            axis_corrections=summary.axis_corrections,
            max_stall_seconds=summary.max_stall_seconds,
            stuck_racers=summary.stuck_racers,
            finished_count=summary.finished_count,
            total_racers=summary.total_racers,
            launch_angles=angles_str,
        )
        all_scored.append(row)

        if summary.completed:
            completed_cnt += 1
        if summary.stuck_racers > 0:
            stuck_cnt += 1
        if summary.looping_racers > 0:
            loop_cnt += 1
        if summary.lead_changes < args.min_lead_changes:
            low_lead_cnt += 1

        if args.exclude_stuck and (
            not summary.completed
            or summary.stuck_racers > 0
            or summary.looping_racers > 0
        ):
            continue
        if summary.lead_changes < args.min_lead_changes:
            continue
        if args.min_score is not None and score < args.min_score:
            continue

        results.append(row)

    sort_key = lambda r: (
        -r.score,
        r.looping_racers,
        r.stuck_racers,
        -r.lead_changes,
        r.avg_revisit_ratio,
        r.seed,
    )
    results.sort(key=sort_key)
    all_scored.sort(key=sort_key)

    n_eval = max(1, len(all_scored))
    avg_prog = sum(r.progress_ratio for r in all_scored) / n_eval
    avg_dur = sum(r.duration_seconds for r in all_scored) / n_eval
    avg_stall = sum(r.max_stall_seconds for r in all_scored) / n_eval
    avg_rev = sum(r.avg_revisit_ratio for r in all_scored) / n_eval
    avg_br = sum(r.bounce_rate for r in all_scored) / n_eval

    print(
        f"[INFO] Evaluadas: {len(all_scored)} | Completadas: {completed_cnt} | "
        f"Con stuck: {stuck_cnt} | Con bucle: {loop_cnt} | "
        f"Lead<{args.min_lead_changes}: {low_lead_cnt} | Aprobadas: {len(results)}",
        file=sys.stderr,
    )
    print(
        f"[INFO] Promedios -> progreso: {avg_prog:.2f} | duracion: {avg_dur:.1f}s | "
        f"stall_max: {avg_stall:.1f}s | revisit: {avg_rev:.2f} | rebotes/s: {avg_br:.1f}",
        file=sys.stderr,
    )

    if not results and all_scored:
        print("[INFO] 0 seeds pasaron los filtros. Top 5 sin filtrar:", file=sys.stderr)
        for r in all_scored[:5]:
            print(
                f"       seed={r.seed:<5} score={r.score:<6.2f} done={r.completed} "
                f"prog={r.progress_ratio:.2f} t={r.duration_seconds:.1f}s "
                f"lead={r.lead_changes} stuck={r.stuck_racers} loop={r.looping_racers} "
                f"stall={r.max_stall_seconds:.1f}s rev={r.avg_revisit_ratio:.2f}",
                file=sys.stderr,
            )

    if args.top is not None and args.top > 0:
        results = results[: args.top]

    if args.format == "json":
        output = json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False)
    else:
        output = _format_csv(results)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output, encoding="utf-8")
        print(f"[OK] {len(results)} seeds guardadas en {out_path}", file=sys.stderr)
    else:
        sys.stdout.write(output)
        if output and not output.endswith("\n"):
            sys.stdout.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
