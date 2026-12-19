from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
from typing import Literal

import numpy as np
import pymunk

from engine.validator import DoorSpec, ValidatedMap

FIXED_DT: float = 1.0 / 240.0
DEFAULT_SUBSTEPS_PER_FRAME: int = 4  # 4 * (1/240) = 1/60s por frame de video

COLLISION_RACER: int = 1
COLLISION_SOLID: int = 2
COLLISION_DESTRUCTIBLE: int = 3
COLLISION_FINISH: int = 4
COLLISION_DOOR: int = 5

RACER_PALETTE: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("CORAL", (255, 92, 92)),
    ("CIAN", (56, 217, 255)),
    ("AMBAR", (255, 196, 54)),
    ("LIMA", (94, 234, 125)),
    ("VIOLETA", (184, 122, 255)),
    ("NARANJA", (255, 138, 61)),
    ("ROSA", (255, 107, 189)),
    ("MENTA", (64, 240, 200)),
)

EventKind = Literal[
    "bounce",
    "block_hit",
    "block_blocked",
    "block_break",
    "gate_open",
    "door_state",
    "racer_finish",
]
ColliderShape = Literal["circle", "square"]


@dataclass(frozen=True)
class TileRect:
    """Rectángulo fusionado por greedy meshing en coordenadas de tiles y píxeles."""

    row: int
    col: int
    width_tiles: int
    height_tiles: int
    x: float
    y: float
    w: float
    h: float

    @property
    def center_x(self) -> float:
        return self.x + self.w * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.h * 0.5


@dataclass(frozen=True)
class PhysicsEvent:
    """Evento determinista emitido tras procesar cada substep de física."""

    kind: EventKind
    step_index: int
    sim_time: float
    x: float
    y: float
    racer_id: int
    row: int | None = None
    col: int | None = None
    tile_type: str | None = None
    gate_id: str | None = None
    owner_id: int | None = None
    door_state: str | None = None
    hp_after: int | None = None
    max_hp: int | None = None
    impact_speed: float = 0.0
    rank: int | None = None
    color: tuple[int, int, int] = (255, 255, 255)


@dataclass
class DestructibleBlock:
    """Estado de un bloque breakable (opcionalmente con dueño) o celda de compuerta."""

    row: int
    col: int
    tile_type: str
    gate_id: str | None
    x: float
    y: float
    size: float
    max_hp: int
    shape: pymunk.Shape
    owner_id: int | None = None
    owner_name: str | None = None
    owner_color: tuple[int, int, int] | None = None

    @property
    def center_x(self) -> float:
        return self.x + self.size * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.size * 0.5


@dataclass
class DynamicDoorState:
    """Estado runtime de una puerta progresiva o intermitente en pymunk."""

    spec: DoorSpec
    x: float
    y: float
    w: float
    h: float
    progress: float = 0.0           # 0.0 = abierta, 1.0 = cerrada
    phase: str = "open"             # "open" | "closing" | "closed" | "opening"
    leaf_rects: tuple[tuple[float, float, float, float], ...] = ()
    shapes: list[pymunk.Poly | None] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.shapes is None:
            n_leaves = 2 if self.spec.direction == "center" else 1
            self.shapes = [None] * n_leaves

    @property
    def center_x(self) -> float:
        return self.x + self.w * 0.5

    @property
    def center_y(self) -> float:
        return self.y + self.h * 0.5


@dataclass
class RacerState:
    """Estado físico, trayectoria y telemetría de un corredor en gravedad cero."""

    racer_id: int
    name: str
    color: tuple[int, int, int]
    size: float
    body: pymunk.Body
    shape: pymunk.Shape
    launch_angle_deg: float = 90.0
    last_dir_x: float = 0.0
    last_dir_y: float = 1.0
    finished: bool = False
    finish_step: int | None = None
    finish_time: float | None = None
    finish_rank: int | None = None
    best_y: float = 0.0
    last_progress_step: int = 0
    max_stall_steps: int = 0
    blocks_broken: int = 0
    hits_dealt: int = 0
    wall_bounces: int = 0
    block_bounces: int = 0
    racer_bounces: int = 0
    axis_corrections: int = 0
    last_cell: tuple[int, int] | None = None
    cell_entries: int = 0
    visited_cells: dict[tuple[int, int], int] | None = None
    recent_cells: deque[tuple[int, int]] | None = None
    _just_bounced: bool = False

    def __post_init__(self) -> None:
        if self.visited_cells is None:
            self.visited_cells = {}
        if self.recent_cells is None:
            self.recent_cells = deque(maxlen=40)

    @property
    def x(self) -> float:
        return float(self.body.position.x)

    @property
    def y(self) -> float:
        return float(self.body.position.y)

    @property
    def vx(self) -> float:
        return float(self.body.velocity.x)

    @property
    def vy(self) -> float:
        return float(self.body.velocity.y)

    @property
    def angle(self) -> float:
        return float(self.body.angle)

    @property
    def total_bounces(self) -> int:
        return self.wall_bounces + self.block_bounces + self.racer_bounces

    @property
    def unique_cells_visited(self) -> int:
        return len(self.visited_cells) if self.visited_cells is not None else 0

    @property
    def revisit_ratio(self) -> float:
        if self.cell_entries <= 1:
            return 0.0
        return max(0.0, 1.0 - (self.unique_cells_visited / self.cell_entries))

    @property
    def recent_unique_cells(self) -> int:
        return len(set(self.recent_cells)) if self.recent_cells else 0


@dataclass(frozen=True)
class PhysicsConfig:
    """Parámetros de simulación determinista sin gravedad con rebote continuo."""

    dt: float = FIXED_DT
    iterations: int = 12
    collider_shape: ColliderShape = "circle"
    target_speed: float = 560.0
    racer_size_ratio: float = 0.58
    racer_bevel: float = 2.5
    racer_mass: float = 1.0
    elasticity: float = 1.0
    friction: float = 0.0
    min_launch_deg: float = 40.0
    max_launch_deg: float = 140.0
    dead_vertical_half_deg: float = 6.0
    min_axis_component: float = 0.22
    min_hit_speed: float = 120.0
    hit_cooldown_steps: int = 10
    progress_epsilon: float = 12.0
    overtake_grace_steps: int = 60
    post_finish_damping: float = 0.986
    loop_window_entries: int = 40
    loop_max_unique_cells: int = 5
    num_racers: int | None = None


@dataclass(frozen=True)
class RaceSummary:
    """Resumen completo de una carrera simulada (compatible con renderer y score_seeds)."""

    seed: int
    map_name: str
    completed: bool
    all_finished: bool
    duration_seconds: float
    total_steps: int
    finished_count: int
    total_racers: int
    winner_id: int | None
    winner_name: str | None
    lead_changes: int
    rank_swaps: int
    blocks_hit: int
    blocks_broken: int
    gates_opened: int
    total_gates: int
    max_stall_seconds: float
    stuck_racers: int
    finish_spread_seconds: float
    ranking: tuple[int, ...]
    finish_times: dict[int, float | None]
    wall_bounces: int = 0
    block_bounces: int = 0
    racer_bounces: int = 0
    total_bounces: int = 0
    bounce_rate: float = 0.0
    axis_corrections: int = 0
    avg_revisit_ratio: float = 0.0
    max_revisit_ratio: float = 0.0
    looping_racers: int = 0
    progress_ratio: float = 0.0
    launch_angles_deg: tuple[float, ...] = ()


@dataclass(frozen=True)
class _PendingHit:
    racer_id: int
    row: int
    col: int
    impact_speed: float


def greedy_mesh_mask(mask: np.ndarray, tile_size: int) -> tuple[TileRect, ...]:
    """Fusiona celdas True contiguas en rectángulos maximales (greedy meshing 2D)."""
    height, width = mask.shape
    visited = np.zeros((height, width), dtype=bool)
    rects: list[TileRect] = []

    for r in range(height):
        for c in range(width):
            if not mask[r, c] or visited[r, c]:
                continue

            rect_w = 1
            while c + rect_w < width and mask[r, c + rect_w] and not visited[r, c + rect_w]:
                rect_w += 1

            rect_h = 1
            while r + rect_h < height:
                row_slice = mask[r + rect_h, c : c + rect_w]
                vis_slice = visited[r + rect_h, c : c + rect_w]
                if np.all(row_slice) and not np.any(vis_slice):
                    rect_h += 1
                else:
                    break

            visited[r : r + rect_h, c : c + rect_w] = True
            rects.append(
                TileRect(
                    row=r,
                    col=c,
                    width_tiles=rect_w,
                    height_tiles=rect_h,
                    x=float(c * tile_size),
                    y=float(r * tile_size),
                    w=float(rect_w * tile_size),
                    h=float(rect_h * tile_size),
                )
            )

    return tuple(rects)


def _evaluate_door(spec: DoorSpec, sim_time: float) -> tuple[float, str]:
    """Calcula (progress ∈ [0,1], phase) de forma determinista para una puerta."""
    if spec.door_type == "closing_door":
        if sim_time < spec.start_delay:
            return 0.0, "open"
        elapsed = sim_time - spec.start_delay
        if elapsed >= spec.move_duration:
            return 1.0, "closed"
        return elapsed / spec.move_duration, "closing"

    # oscillating_door
    if sim_time < spec.start_delay:
        return (0.0, "open") if spec.initial_state == "open" else (1.0, "closed")

    move = spec.move_duration
    h_open = spec.hold_open
    h_closed = spec.hold_closed
    cycle = move + h_closed + move + h_open
    t = (sim_time - spec.start_delay) % cycle

    if spec.initial_state == "open":
        if t < move:
            return t / move, "closing"
        t -= move
        if t < h_closed:
            return 1.0, "closed"
        t -= h_closed
        if t < move:
            return 1.0 - (t / move), "opening"
        return 0.0, "open"

    # initial_state == "closed"
    if t < move:
        return 1.0 - (t / move), "opening"
    t -= move
    if t < h_open:
        return 0.0, "open"
    t -= h_open
    if t < move:
        return t / move, "closing"
    return 1.0, "closed"


def _compute_door_leaves(
    x: float, y: float, w: float, h: float, axis: str, direction: str, progress: float
) -> tuple[tuple[float, float, float, float], ...]:
    """Devuelve los rectángulos activos (lx, ly, lw, lh) recortados al vano de la puerta."""
    p = max(0.0, min(1.0, progress))
    if p <= 0.0:
        return ()

    if axis == "horizontal":
        if direction == "center":
            leaf_w = (w * 0.5) * p
            return (
                (x, y, leaf_w, h),
                (x + w - leaf_w, y, leaf_w, h),
            )
        leaf_w = w * p
        if direction == "left":
            return ((x, y, leaf_w, h),)
        return ((x + w - leaf_w, y, leaf_w, h),)

    # vertical
    if direction == "center":
        leaf_h = (h * 0.5) * p
        return (
            (x, y, w, leaf_h),
            (x, y + h - leaf_h, w, leaf_h),
        )
    leaf_h = h * p
    if direction == "top":
        return ((x, y, w, leaf_h),)
    return ((x, y + h - leaf_h, w, leaf_h),)


class RacePhysics:
    """Motor físico 2D determinista sin gravedad con bloques por dueño y puertas dinámicas."""

    def __init__(
        self,
        validated_map: ValidatedMap,
        seed: int,
        config: PhysicsConfig | None = None,
    ) -> None:
        self.vmap = validated_map
        self.seed = int(seed)
        self.config = config if config is not None else PhysicsConfig()
        self.rng = random.Random(self.seed)

        self.step_index: int = 0
        self.sim_time: float = 0.0

        self.hp_grid: np.ndarray = validated_map.hp_grid.copy()
        self.max_hp_grid: np.ndarray = validated_map.hp_grid.copy()

        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.iterations = self.config.iterations
        self.space.damping = 1.0

        self._shape_to_racer: dict[pymunk.Shape, int] = {}
        self._shape_to_cell: dict[pymunk.Shape, tuple[int, int]] = {}
        self._last_hit_step: dict[tuple[int, int, int], int] = {}
        self._pending_hits: list[_PendingHit] = []
        self._pending_bounces: list[tuple[int, float, float, float, str]] = []
        self._pending_finishes: list[int] = []
        self._pending_spin_kicks: list[int] = []

        self.solid_rects: tuple[TileRect, ...] = ()
        self.finish_rects: tuple[TileRect, ...] = ()
        self.active_blocks: dict[tuple[int, int], DestructibleBlock] = {}
        self.doors: list[DynamicDoorState] = []
        self.racers: list[RacerState] = []

        self.gate_total: dict[str, int] = {}
        self.gate_remaining: dict[str, int] = {}
        self.gate_opened: set[str] = set()

        self.blocks_hit_count: int = 0
        self.blocks_broken_count: int = 0
        self.wall_bounces_count: int = 0
        self.block_bounces_count: int = 0
        self.racer_bounces_count: int = 0
        self.axis_corrections_count: int = 0
        self.lead_changes: int = 0
        self.rank_swaps: int = 0
        self._prev_leader_id: int | None = None
        self._prev_order: list[int] = []
        self._finish_order: list[int] = []

        self._spawn_min_y: float = 0.0
        self._finish_target_y: float = float(validated_map.pixel_height)

        self._build_world()
        self._build_doors()
        self._build_racers()
        self._setup_collision_handlers()
        self._update_doors(events=[])

        if self.racers:
            self._spawn_min_y = min(r.y for r in self.racers)
        if self.finish_rects:
            self._finish_target_y = min(rect.y for rect in self.finish_rects)

        initial_order = [r.racer_id for r in self.get_standings()]
        self._prev_order = initial_order
        self._prev_leader_id = initial_order[0] if initial_order else None

    def _build_world(self) -> None:
        ts = self.vmap.tile_size
        h, w = self.vmap.height, self.vmap.width

        solid_mask = np.zeros((h, w), dtype=bool)
        finish_mask = np.zeros((h, w), dtype=bool)

        for r in range(h):
            for c in range(w):
                t_type = self.vmap.tile_types[r][c]
                if t_type == "solid":
                    solid_mask[r, c] = True
                elif t_type == "finish":
                    finish_mask[r, c] = True
                elif t_type in ("breakable", "gate"):
                    self._add_destructible_block(r, c, t_type)

        self.solid_rects = greedy_mesh_mask(solid_mask, ts)
        for rect in self.solid_rects:
            verts = [
                (rect.x, rect.y),
                (rect.x + rect.w, rect.y),
                (rect.x + rect.w, rect.y + rect.h),
                (rect.x, rect.y + rect.h),
            ]
            shape = pymunk.Poly(self.space.static_body, verts, radius=0.0)
            shape.elasticity = self.config.elasticity
            shape.friction = self.config.friction
            shape.collision_type = COLLISION_SOLID
            self.space.add(shape)

        self.finish_rects = greedy_mesh_mask(finish_mask, ts)
        for rect in self.finish_rects:
            verts = [
                (rect.x, rect.y),
                (rect.x + rect.w, rect.y),
                (rect.x + rect.w, rect.y + rect.h),
                (rect.x, rect.y + rect.h),
            ]
            shape = pymunk.Poly(self.space.static_body, verts, radius=0.0)
            shape.sensor = True
            shape.collision_type = COLLISION_FINISH
            self.space.add(shape)

    def _add_destructible_block(self, row: int, col: int, tile_type: str) -> None:
        ts = self.vmap.tile_size
        x = float(col * ts)
        y = float(row * ts)
        size = float(ts)
        max_hp = int(self.max_hp_grid[row, col])
        gate_id = self.vmap.gate_ids.get((row, col)) if tile_type == "gate" else None

        owner_id = self.vmap.block_owners.get((row, col)) if tile_type == "breakable" else None
        owner_name = None
        owner_color = None
        if owner_id is not None:
            owner_name, owner_color = RACER_PALETTE[owner_id % len(RACER_PALETTE)]

        verts = [
            (x, y),
            (x + size, y),
            (x + size, y + size),
            (x, y + size),
        ]
        shape = pymunk.Poly(self.space.static_body, verts, radius=0.0)
        shape.elasticity = self.config.elasticity
        shape.friction = self.config.friction
        shape.collision_type = COLLISION_DESTRUCTIBLE
        self.space.add(shape)

        block = DestructibleBlock(
            row=row,
            col=col,
            tile_type=tile_type,
            gate_id=gate_id,
            x=x,
            y=y,
            size=size,
            max_hp=max_hp,
            shape=shape,
            owner_id=owner_id,
            owner_name=owner_name,
            owner_color=owner_color,
        )
        self.active_blocks[(row, col)] = block
        self._shape_to_cell[shape] = (row, col)

        if gate_id is not None:
            self.gate_total[gate_id] = self.gate_total.get(gate_id, 0) + 1
            self.gate_remaining[gate_id] = self.gate_remaining.get(gate_id, 0) + 1

    def _build_doors(self) -> None:
        ts = float(self.vmap.tile_size)
        for spec in self.vmap.doors:
            x = spec.col_min * ts
            y = spec.row_min * ts
            w = (spec.col_max - spec.col_min + 1) * ts
            h = (spec.row_max - spec.row_min + 1) * ts
            progress, phase = _evaluate_door(spec, 0.0)
            self.doors.append(
                DynamicDoorState(
                    spec=spec,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    progress=progress,
                    phase=phase,
                )
            )

    def _sample_launch_angles(self, count: int) -> list[float]:
        lo = self.config.min_launch_deg
        hi = self.config.max_launch_deg
        dead_half = self.config.dead_vertical_half_deg
        span = hi - lo
        sector_w = span / max(1, count)

        angles: list[float] = []
        for idx in range(count):
            sec_lo = lo + idx * sector_w
            sec_hi = sec_lo + sector_w
            deg = self.rng.uniform(sec_lo, sec_hi)
            if abs(deg - 90.0) < dead_half:
                deg = 90.0 - dead_half if deg < 90.0 else 90.0 + dead_half
            angles.append(round(deg, 3))

        self.rng.shuffle(angles)
        return angles

    def _build_racers(self) -> None:
        ts = self.vmap.tile_size
        spawns = list(self.vmap.spawn_points)
        target_count = (
            self.config.num_racers
            if self.config.num_racers is not None
            else len(spawns)
        )
        if target_count < 1:
            raise ValueError("num_racers debe ser >= 1.")

        size = float(ts) * self.config.racer_size_ratio
        mass = self.config.racer_mass
        use_circle = self.config.collider_shape == "circle"

        if use_circle:
            radius = size * 0.5
            moment = pymunk.moment_for_circle(mass, 0.0, radius)
        else:
            bevel = min(self.config.racer_bevel, size * 0.18)
            inner_size = max(4.0, size - bevel * 2.0)
            moment = pymunk.moment_for_box(mass, (size, size))

        order = list(range(target_count))
        self.rng.shuffle(order)
        launch_angles = self._sample_launch_angles(target_count)

        for slot_idx, racer_id in enumerate(order):
            sp_r, sp_c = spawns[slot_idx % len(spawns)]
            wrap_layer = slot_idx // len(spawns)
            jitter_x = self.rng.uniform(-ts * 0.10, ts * 0.10)
            jitter_y = self.rng.uniform(-ts * 0.08, ts * 0.08) - wrap_layer * (size + 4.0)

            cx = (sp_c + 0.5) * ts + jitter_x
            cy = (sp_r + 0.5) * ts + jitter_y

            deg = launch_angles[slot_idx]
            rad = math.radians(deg)
            ux = math.cos(rad)
            uy = math.sin(rad)

            body = pymunk.Body(mass, moment)
            body.position = (cx, cy)
            body.angle = self.rng.uniform(-0.35, 0.35)
            body.velocity = (
                ux * self.config.target_speed,
                uy * self.config.target_speed,
            )
            body.angular_velocity = self.rng.uniform(-4.5, 4.5)

            if use_circle:
                shape: pymunk.Shape = pymunk.Circle(body, radius=radius)
            else:
                shape = pymunk.Poly.create_box(body, (inner_size, inner_size), radius=bevel)

            shape.elasticity = self.config.elasticity
            shape.friction = self.config.friction
            shape.collision_type = COLLISION_RACER

            name, color = RACER_PALETTE[racer_id % len(RACER_PALETTE)]
            if racer_id >= len(RACER_PALETTE):
                name = f"{name}-{racer_id + 1}"

            start_cell = (int(cy // ts), int(cx // ts))
            recent = deque([start_cell], maxlen=self.config.loop_window_entries)
            racer = RacerState(
                racer_id=racer_id,
                name=name,
                color=color,
                size=size,
                body=body,
                shape=shape,
                launch_angle_deg=deg,
                last_dir_x=ux,
                last_dir_y=uy,
                best_y=cy,
                last_progress_step=0,
                last_cell=start_cell,
                cell_entries=1,
                visited_cells={start_cell: 1},
                recent_cells=recent,
            )
            self.space.add(body, shape)
            self.racers.append(racer)
            self._shape_to_racer[shape] = racer_id

        self.racers.sort(key=lambda r: r.racer_id)

    def _setup_collision_handlers(self) -> None:
        solid_handler = self.space.add_collision_handler(COLLISION_RACER, COLLISION_SOLID)
        solid_handler.begin = self._on_racer_solid_begin
        solid_handler.post_solve = self._on_racer_solid_post_solve

        door_handler = self.space.add_collision_handler(COLLISION_RACER, COLLISION_DOOR)
        door_handler.begin = self._on_racer_door_begin
        door_handler.post_solve = self._on_racer_solid_post_solve

        destructible_handler = self.space.add_collision_handler(
            COLLISION_RACER, COLLISION_DESTRUCTIBLE
        )
        destructible_handler.begin = self._on_racer_block_begin
        destructible_handler.post_solve = self._on_racer_block_post_solve

        racer_handler = self.space.add_collision_handler(COLLISION_RACER, COLLISION_RACER)
        racer_handler.begin = self._on_racer_racer_begin
        racer_handler.post_solve = self._on_racer_racer_post_solve

        finish_handler = self.space.add_collision_handler(COLLISION_RACER, COLLISION_FINISH)
        finish_handler.begin = self._on_racer_finish_begin

    def _on_racer_solid_begin(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> bool:
        del space, data
        racer_shape, _solid_shape = arbiter.shapes
        racer_id = self._shape_to_racer.get(racer_shape)
        if racer_id is not None:
            racer = self.racers[racer_id]
            if not racer.finished:
                racer.wall_bounces += 1
                self.wall_bounces_count += 1
                self._pending_spin_kicks.append(racer_id)
                self._pending_bounces.append(
                    (racer_id, racer.x, racer.y, float(racer.body.velocity.length), "solid")
                )
        return True

    def _on_racer_door_begin(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> bool:
        del space, data
        racer_shape, _door_shape = arbiter.shapes
        racer_id = self._shape_to_racer.get(racer_shape)
        if racer_id is not None:
            racer = self.racers[racer_id]
            if not racer.finished:
                racer.wall_bounces += 1
                self.wall_bounces_count += 1
                self._pending_spin_kicks.append(racer_id)
                self._pending_bounces.append(
                    (racer_id, racer.x, racer.y, float(racer.body.velocity.length), "door")
                )
        return True

    def _on_racer_solid_post_solve(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> None:
        del space, data
        racer_shape, _other = arbiter.shapes
        racer_id = self._shape_to_racer.get(racer_shape)
        if racer_id is not None:
            self.racers[racer_id]._just_bounced = True

    def _on_racer_block_begin(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> bool:
        del space, data
        racer_shape, block_shape = arbiter.shapes
        racer_id = self._shape_to_racer.get(racer_shape)
        cell = self._shape_to_cell.get(block_shape)
        if racer_id is None or cell is None:
            return True

        racer = self.racers[racer_id]
        if not racer.finished:
            racer.block_bounces += 1
            self.block_bounces_count += 1
            self._pending_spin_kicks.append(racer_id)
            self._pending_bounces.append(
                (racer_id, racer.x, racer.y, float(racer.body.velocity.length), "breakable")
            )

        normal = arbiter.normal
        normal_speed = float(racer.body.velocity.dot(normal))
        total_speed = float(racer.body.velocity.length)
        impact_speed = max(normal_speed, total_speed * 0.65)

        if impact_speed >= self.config.min_hit_speed:
            self._pending_hits.append(
                _PendingHit(
                    racer_id=racer_id,
                    row=cell[0],
                    col=cell[1],
                    impact_speed=impact_speed,
                )
            )
        return True

    def _on_racer_block_post_solve(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> None:
        del space, data
        racer_shape, _block_shape = arbiter.shapes
        racer_id = self._shape_to_racer.get(racer_shape)
        if racer_id is not None:
            self.racers[racer_id]._just_bounced = True

    def _on_racer_racer_begin(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> bool:
        del space, data
        shape_a, shape_b = arbiter.shapes
        id_a = self._shape_to_racer.get(shape_a)
        id_b = self._shape_to_racer.get(shape_b)
        if id_a is not None and id_b is not None:
            ra, rb = self.racers[id_a], self.racers[id_b]
            if not (ra.finished and rb.finished):
                ra.racer_bounces += 1
                rb.racer_bounces += 1
                self.racer_bounces_count += 1
                self._pending_spin_kicks.append(id_a)
                self._pending_spin_kicks.append(id_b)
                self._pending_bounces.append(
                    (
                        id_a,
                        (ra.x + rb.x) * 0.5,
                        (ra.y + rb.y) * 0.5,
                        max(float(ra.body.velocity.length), float(rb.body.velocity.length)),
                        "racer",
                    )
                )
        return True

    def _on_racer_racer_post_solve(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> None:
        del space, data
        shape_a, shape_b = arbiter.shapes
        id_a = self._shape_to_racer.get(shape_a)
        id_b = self._shape_to_racer.get(shape_b)
        if id_a is not None:
            self.racers[id_a]._just_bounced = True
        if id_b is not None:
            self.racers[id_b]._just_bounced = True

    def _on_racer_finish_begin(
        self, arbiter: pymunk.Arbiter, space: pymunk.Space, data: dict
    ) -> bool:
        del space, data
        racer_shape, _finish_shape = arbiter.shapes
        racer_id = self._shape_to_racer.get(racer_shape)
        if racer_id is not None:
            self._pending_finishes.append(racer_id)
        return True

    def _update_doors(self, events: list[PhysicsEvent]) -> None:
        """Actualiza la posición/geometría física de puertas progresivas e intermitentes."""
        min_dim = 2.0

        for door in self.doors:
            prev_phase = door.phase
            progress, phase = _evaluate_door(door.spec, self.sim_time)
            door.progress = progress
            door.phase = phase
            leaves = _compute_door_leaves(
                door.x, door.y, door.w, door.h, door.spec.axis, door.spec.direction, progress
            )
            door.leaf_rects = leaves

            if phase != prev_phase:
                events.append(
                    PhysicsEvent(
                        kind="door_state",
                        step_index=self.step_index,
                        sim_time=self.sim_time,
                        x=door.center_x,
                        y=door.center_y,
                        racer_id=-1,
                        tile_type=door.spec.door_type,
                        gate_id=door.spec.door_id,
                        door_state=phase,
                    )
                )

            for idx in range(len(door.shapes)):
                existing = door.shapes[idx]
                if idx >= len(leaves):
                    if existing is not None:
                        self.space.remove(existing)
                        door.shapes[idx] = None
                    continue

                lx, ly, lw, lh = leaves[idx]
                if lw < min_dim or lh < min_dim:
                    if existing is not None:
                        self.space.remove(existing)
                        door.shapes[idx] = None
                    continue

                verts = [
                    (lx, ly),
                    (lx + lw, ly),
                    (lx + lw, ly + lh),
                    (lx, ly + lh),
                ]
                if existing is None:
                    shape = pymunk.Poly(self.space.static_body, verts, radius=0.0)
                    shape.elasticity = self.config.elasticity
                    shape.friction = self.config.friction
                    shape.collision_type = COLLISION_DOOR
                    self.space.add(shape)
                    door.shapes[idx] = shape
                else:
                    existing.unsafe_set_vertices(verts)
                    self.space.reindex_shape(existing)

            # Protección anti-aplastamiento: si una puerta al cerrarse solapa a un corredor,
            # lo desplaza suavemente fuera del eje de deslizamiento.
            if phase == "closing" and leaves:
                self._eject_racers_from_door(door)

    def _eject_racers_from_door(self, door: DynamicDoorState) -> None:
        pad = 2.0
        for racer in self.racers:
            if racer.finished:
                continue
            half = racer.size * 0.5
            rx, ry = racer.x, racer.y
            for lx, ly, lw, lh in door.leaf_rects:
                if lw < 2.0 or lh < 2.0:
                    continue
                if (rx + half > lx) and (rx - half < lx + lw) and (ry + half > ly) and (ry - half < ly + lh):
                    if door.spec.axis == "horizontal":
                        # Empujar hacia arriba o abajo según qué lado del centro esté más cerca.
                        if ry >= door.center_y:
                            new_y = door.y + door.h + half + pad
                            vy = abs(racer.last_dir_y) if abs(racer.last_dir_y) > 0.25 else 0.5
                        else:
                            new_y = door.y - half - pad
                            vy = -(abs(racer.last_dir_y) if abs(racer.last_dir_y) > 0.25 else 0.5)
                        racer.body.position = (rx, new_y)
                        sx = 1.0 if racer.last_dir_x >= 0 else -1.0
                        ux = sx * math.sqrt(max(0.0, 1.0 - vy * vy))
                        racer.body.velocity = (
                            ux * self.config.target_speed,
                            vy * self.config.target_speed,
                        )
                        racer.last_dir_x, racer.last_dir_y = ux, vy
                    else:
                        if rx >= door.center_x:
                            new_x = door.x + door.w + half + pad
                            vx = abs(racer.last_dir_x) if abs(racer.last_dir_x) > 0.25 else 0.5
                        else:
                            new_x = door.x - half - pad
                            vx = -(abs(racer.last_dir_x) if abs(racer.last_dir_x) > 0.25 else 0.5)
                        racer.body.position = (new_x, ry)
                        sy = 1.0 if racer.last_dir_y >= 0 else -1.0
                        uy = sy * math.sqrt(max(0.0, 1.0 - vx * vx))
                        racer.body.velocity = (
                            vx * self.config.target_speed,
                            uy * self.config.target_speed,
                        )
                        racer.last_dir_x, racer.last_dir_y = vx, uy
                    break

    def _process_pending_bounces(self, events: list[PhysicsEvent]) -> None:
        if not self._pending_bounces:
            return
        for racer_id, bx, by, spd, surface_type in sorted(self._pending_bounces, key=lambda b: (b[0], b[4])):
            racer = self.racers[racer_id]
            events.append(
                PhysicsEvent(
                    kind="bounce",
                    step_index=self.step_index,
                    sim_time=self.sim_time,
                    x=bx,
                    y=by,
                    racer_id=racer_id,
                    tile_type=surface_type,
                    impact_speed=spd,
                    color=racer.color,
                )
            )
        self._pending_bounces.clear()

    def _process_pending_hits(self, events: list[PhysicsEvent]) -> None:
        if not self._pending_hits:
            return

        self._pending_hits.sort(key=lambda h: (h.racer_id, h.row, h.col))

        for hit in self._pending_hits:
            coord = (hit.row, hit.col)
            block = self.active_blocks.get(coord)
            if block is None:
                continue

            current_hp = int(self.hp_grid[hit.row, hit.col])
            if current_hp <= 0:
                continue

            key = (hit.racer_id, hit.row, hit.col)
            last_step = self._last_hit_step.get(key, -10_000)
            if self.step_index - last_step < self.config.hit_cooldown_steps:
                continue

            self._last_hit_step[key] = self.step_index
            racer = self.racers[hit.racer_id]

            # Filtro por color/dueño: solo el corredor dueño daña este breakable.
            if block.owner_id is not None and hit.racer_id != block.owner_id:
                events.append(
                    PhysicsEvent(
                        kind="block_blocked",
                        step_index=self.step_index,
                        sim_time=self.sim_time,
                        x=block.center_x,
                        y=block.center_y,
                        racer_id=hit.racer_id,
                        row=hit.row,
                        col=hit.col,
                        tile_type=block.tile_type,
                        owner_id=block.owner_id,
                        hp_after=current_hp,
                        max_hp=block.max_hp,
                        impact_speed=hit.impact_speed,
                        color=block.owner_color or (220, 220, 235),
                    )
                )
                continue

            new_hp = current_hp - 1
            self.hp_grid[hit.row, hit.col] = new_hp
            self.blocks_hit_count += 1
            racer.hits_dealt += 1
            if not racer.finished:
                racer.last_progress_step = self.step_index

            events.append(
                PhysicsEvent(
                    kind="block_hit",
                    step_index=self.step_index,
                    sim_time=self.sim_time,
                    x=block.center_x,
                    y=block.center_y,
                    racer_id=hit.racer_id,
                    row=hit.row,
                    col=hit.col,
                    tile_type=block.tile_type,
                    gate_id=block.gate_id,
                    owner_id=block.owner_id,
                    hp_after=new_hp,
                    max_hp=block.max_hp,
                    impact_speed=hit.impact_speed,
                    color=block.owner_color or racer.color,
                )
            )

            if new_hp <= 0:
                self._destroy_block(block, hit, racer, events)

        self._pending_hits.clear()

    def _destroy_block(
        self,
        block: DestructibleBlock,
        hit: _PendingHit,
        racer: RacerState,
        events: list[PhysicsEvent],
    ) -> None:
        coord = (block.row, block.col)
        popped = self.active_blocks.pop(coord, None)
        if popped is None:
            return

        self._shape_to_cell.pop(popped.shape, None)
        self.space.remove(popped.shape)
        self.blocks_broken_count += 1
        racer.blocks_broken += 1

        events.append(
            PhysicsEvent(
                kind="block_break",
                step_index=self.step_index,
                sim_time=self.sim_time,
                x=popped.center_x,
                y=popped.center_y,
                racer_id=hit.racer_id,
                row=popped.row,
                col=popped.col,
                tile_type=popped.tile_type,
                gate_id=popped.gate_id,
                owner_id=popped.owner_id,
                hp_after=0,
                max_hp=popped.max_hp,
                impact_speed=hit.impact_speed,
                color=popped.owner_color or racer.color,
            )
        )

        if popped.gate_id is not None:
            rem = self.gate_remaining.get(popped.gate_id, 0) - 1
            self.gate_remaining[popped.gate_id] = max(0, rem)
            if rem <= 0 and popped.gate_id not in self.gate_opened:
                self.gate_opened.add(popped.gate_id)
                events.append(
                    PhysicsEvent(
                        kind="gate_open",
                        step_index=self.step_index,
                        sim_time=self.sim_time,
                        x=popped.center_x,
                        y=popped.center_y,
                        racer_id=hit.racer_id,
                        row=popped.row,
                        col=popped.col,
                        tile_type="gate",
                        gate_id=popped.gate_id,
                        hp_after=0,
                        max_hp=popped.max_hp,
                        impact_speed=hit.impact_speed,
                        color=racer.color,
                    )
                )

    def _process_pending_finishes(self, events: list[PhysicsEvent]) -> None:
        if not self._pending_finishes:
            return

        for racer_id in sorted(set(self._pending_finishes)):
            racer = self.racers[racer_id]
            if racer.finished:
                continue

            rank = len(self._finish_order) + 1
            self._finish_order.append(racer_id)
            racer.finished = True
            racer.finish_step = self.step_index
            racer.finish_time = self.sim_time
            racer.finish_rank = rank

            events.append(
                PhysicsEvent(
                    kind="racer_finish",
                    step_index=self.step_index,
                    sim_time=self.sim_time,
                    x=racer.x,
                    y=racer.y,
                    racer_id=racer_id,
                    rank=rank,
                    color=racer.color,
                )
            )

        self._pending_finishes.clear()

    def _apply_spin_kicks(self) -> None:
        if not self._pending_spin_kicks:
            return
        for racer_id in sorted(set(self._pending_spin_kicks)):
            racer = self.racers[racer_id]
            if racer.finished:
                continue
            sign = 1.0 if ((self.step_index + racer_id + self.seed) % 2 == 0) else -1.0
            new_spin = racer.body.angular_velocity * 0.6 + sign * 3.8
            racer.body.angular_velocity = max(-10.0, min(10.0, new_spin))
        self._pending_spin_kicks.clear()

    def _regulate_velocity(self, racer: RacerState) -> None:
        vx = float(racer.body.velocity.x)
        vy = float(racer.body.velocity.y)
        spd = math.hypot(vx, vy)

        if spd > 1e-4:
            ux, uy = vx / spd, vy / spd
        else:
            ux, uy = racer.last_dir_x, racer.last_dir_y

        if racer._just_bounced:
            racer._just_bounced = False
            min_comp = self.config.min_axis_component
            adjusted = False

            if abs(uy) < min_comp:
                uy = min_comp
                sx = 1.0 if ux >= 0.0 else -1.0
                ux = sx * math.sqrt(max(0.0, 1.0 - uy * uy))
                adjusted = True
            elif abs(ux) < min_comp:
                if abs(ux) > 1e-4:
                    sx = math.copysign(1.0, ux)
                else:
                    sx = 1.0 if ((self.step_index + racer.racer_id + self.seed) % 2 == 0) else -1.0
                ux = sx * min_comp
                sy = 1.0 if uy >= 0.0 else -1.0
                uy = sy * math.sqrt(max(0.0, 1.0 - ux * ux))
                adjusted = True

            if adjusted:
                racer.axis_corrections += 1
                self.axis_corrections_count += 1

        racer.last_dir_x = ux
        racer.last_dir_y = uy
        target = self.config.target_speed
        racer.body.velocity = (ux * target, uy * target)

    def _update_racers_and_telemetry(self) -> None:
        eps = self.config.progress_epsilon
        ts = self.vmap.tile_size

        for racer in self.racers:
            if racer.finished:
                racer.body.velocity = racer.body.velocity * self.config.post_finish_damping
                racer.body.angular_velocity *= 0.985
                racer._just_bounced = False
                continue

            self._regulate_velocity(racer)

            if racer.y > racer.best_y + eps:
                racer.best_y = racer.y
                racer.last_progress_step = self.step_index
            stall_now = self.step_index - racer.last_progress_step
            if stall_now > racer.max_stall_steps:
                racer.max_stall_steps = stall_now

            cell = (int(racer.y // ts), int(racer.x // ts))
            if cell != racer.last_cell:
                racer.last_cell = cell
                racer.cell_entries += 1
                if racer.visited_cells is not None:
                    racer.visited_cells[cell] = racer.visited_cells.get(cell, 0) + 1
                if racer.recent_cells is not None:
                    racer.recent_cells.append(cell)

        if self.step_index >= self.config.overtake_grace_steps:
            standings = self.get_standings()
            current_order = [r.racer_id for r in standings]
            if current_order and self._prev_leader_id is not None:
                if current_order[0] != self._prev_leader_id:
                    self.lead_changes += 1
            if self._prev_order and current_order != self._prev_order:
                prev_pos = {rid: idx for idx, rid in enumerate(self._prev_order)}
                curr_pos = {rid: idx for idx, rid in enumerate(current_order)}
                ids = current_order
                swaps = 0
                for i in range(len(ids)):
                    for j in range(i + 1, len(ids)):
                        a, b = ids[i], ids[j]
                        if prev_pos[a] > prev_pos[b] and curr_pos[a] < curr_pos[b]:
                            swaps += 1
                self.rank_swaps += swaps
            self._prev_order = current_order
            if current_order:
                self._prev_leader_id = current_order[0]

    def step(self) -> list[PhysicsEvent]:
        events: list[PhysicsEvent] = []
        self.space.step(self.config.dt)
        self.step_index += 1
        self.sim_time = self.step_index * self.config.dt

        self._update_doors(events)
        self._process_pending_bounces(events)
        self._process_pending_hits(events)
        self._process_pending_finishes(events)
        self._apply_spin_kicks()
        self._update_racers_and_telemetry()
        return events

    def step_frame(
        self, substeps: int = DEFAULT_SUBSTEPS_PER_FRAME
    ) -> list[PhysicsEvent]:
        all_events: list[PhysicsEvent] = []
        for _ in range(substeps):
            all_events.extend(self.step())
        return all_events

    def get_standings(self) -> list[RacerState]:
        return sorted(
            self.racers,
            key=lambda r: (
                0 if r.finished else 1,
                r.finish_rank if r.finish_rank is not None else 0,
                -r.y,
                r.racer_id,
            ),
        )

    def get_leader(self) -> RacerState:
        return self.get_standings()[0]

    def get_pack_center_y(self) -> float:
        standings = self.get_standings()
        if not standings:
            return 0.0
        leader_y = standings[0].y
        active = [r.y for r in standings if not r.finished]
        if not active:
            return sum(r.y for r in standings) / len(standings)
        avg_active_y = sum(active) / len(active)
        return leader_y * 0.65 + avg_active_y * 0.35

    def get_block_damage_ratio(self, row: int, col: int) -> float:
        max_hp = int(self.max_hp_grid[row, col])
        if max_hp <= 0:
            return 0.0
        cur_hp = max(0, int(self.hp_grid[row, col]))
        return 1.0 - (cur_hp / max_hp)

    @property
    def is_race_finished(self) -> bool:
        return len(self._finish_order) >= len(self.racers)

    @property
    def has_winner(self) -> bool:
        return len(self._finish_order) > 0

    def build_summary(self, stall_threshold_seconds: float = 8.0) -> RaceSummary:
        standings = self.get_standings()
        ranking = tuple(r.racer_id for r in standings)
        finish_times = {r.racer_id: r.finish_time for r in self.racers}
        valid_times = [t for t in finish_times.values() if t is not None]

        winner_id = self._finish_order[0] if self._finish_order else None
        winner_name = self.racers[winner_id].name if winner_id is not None else None

        max_stall_steps = max((r.max_stall_steps for r in self.racers), default=0)
        stall_steps_limit = int(stall_threshold_seconds / self.config.dt)
        stuck_racers = sum(
            1
            for r in self.racers
            if not r.finished and (self.step_index - r.last_progress_step) >= stall_steps_limit
        )

        revisit_ratios = [r.revisit_ratio for r in self.racers]
        avg_revisit = sum(revisit_ratios) / len(revisit_ratios) if revisit_ratios else 0.0
        max_revisit = max(revisit_ratios, default=0.0)

        looping_racers = sum(
            1
            for r in self.racers
            if not r.finished
            and r.recent_cells is not None
            and len(r.recent_cells) >= self.config.loop_window_entries
            and len(set(r.recent_cells)) <= self.config.loop_max_unique_cells
        )

        total_bounces = (
            self.wall_bounces_count + self.block_bounces_count + self.racer_bounces_count
        )
        bounce_rate = total_bounces / max(0.001, self.sim_time)

        span_y = max(1.0, self._finish_target_y - self._spawn_min_y)
        best_pack_y = max((r.best_y for r in self.racers), default=self._spawn_min_y)
        progress_ratio = max(0.0, min(1.0, (best_pack_y - self._spawn_min_y) / span_y))

        spread = max(valid_times) - min(valid_times) if len(valid_times) >= 2 else 0.0

        return RaceSummary(
            seed=self.seed,
            map_name=self.vmap.name,
            completed=self.has_winner,
            all_finished=self.is_race_finished,
            duration_seconds=round(self.sim_time, 4),
            total_steps=self.step_index,
            finished_count=len(self._finish_order),
            total_racers=len(self.racers),
            winner_id=winner_id,
            winner_name=winner_name,
            lead_changes=self.lead_changes,
            rank_swaps=self.rank_swaps,
            blocks_hit=self.blocks_hit_count,
            blocks_broken=self.blocks_broken_count,
            gates_opened=len(self.gate_opened),
            total_gates=len(self.gate_total),
            max_stall_seconds=round(max_stall_steps * self.config.dt, 4),
            stuck_racers=stuck_racers,
            finish_spread_seconds=round(spread, 4),
            ranking=ranking,
            finish_times=finish_times,
            wall_bounces=self.wall_bounces_count,
            block_bounces=self.block_bounces_count,
            racer_bounces=self.racer_bounces_count,
            total_bounces=total_bounces,
            bounce_rate=round(bounce_rate, 2),
            axis_corrections=self.axis_corrections_count,
            avg_revisit_ratio=round(avg_revisit, 4),
            max_revisit_ratio=round(max_revisit, 4),
            looping_racers=looping_racers,
            progress_ratio=round(progress_ratio, 4),
            launch_angles_deg=tuple(r.launch_angle_deg for r in self.racers),
        )

    def run_headless(
        self,
        max_seconds: float = 60.0,
        grace_after_winner: float = 3.0,
        stall_abort_seconds: float = 18.0,
        stall_threshold_seconds: float = 8.0,
    ) -> RaceSummary:
        max_steps = int(round(max_seconds / self.config.dt))
        grace_steps = int(round(grace_after_winner / self.config.dt))
        stall_abort_steps = int(round(stall_abort_seconds / self.config.dt))

        first_finish_step: int | None = None

        while self.step_index < max_steps:
            self.step()

            if self.has_winner and first_finish_step is None:
                first_finish_step = self.step_index

            if self.is_race_finished:
                break

            if (
                first_finish_step is not None
                and (self.step_index - first_finish_step) >= grace_steps
            ):
                break

            if not self.has_winner and all(
                (self.step_index - r.last_progress_step) >= stall_abort_steps
                for r in self.racers
            ):
                break

        return self.build_summary(stall_threshold_seconds=stall_threshold_seconds)