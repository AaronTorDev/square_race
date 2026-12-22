from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import pygame

from engine.physics import (
    DEFAULT_SUBSTEPS_PER_FRAME,
    FIXED_DT,
    PhysicsConfig,
    PhysicsEvent,
    RACER_PALETTE,
    RacePhysics,
)
from engine.validator import (
    MapValidationError,
    OWNER_PALETTE_INDEX,
    ValidatedMap,
    validate_map_dict,
)

# Colores de interfaz del Studio.
UI_BG = (11, 14, 22)
PANEL_BG = (18, 23, 36)
PANEL_BORDER = (52, 64, 92)
CARD_BG = (25, 32, 48)
INPUT_BG = (13, 17, 27)
INPUT_ACTIVE = (76, 154, 255)
BTN_BG = (38, 48, 72)
BTN_HOVER = (52, 66, 98)
BTN_ACCENT = (58, 142, 245)
BTN_SUCCESS = (38, 180, 118)
BTN_DANGER = (210, 74, 86)
TEXT_MAIN = (240, 244, 255)
TEXT_DIM = (150, 164, 194)
TEXT_WARN = (255, 194, 72)
TEXT_ERR = (255, 102, 112)
TEXT_OK = (84, 230, 150)

DEFAULT_TEMPLATE_LEGEND: dict[str, dict[str, Any]] = {
    "#": {"type": "solid"},
    ".": {"type": "air"},
    "S": {"type": "spawn"},
    "F": {"type": "finish"},
    "B": {"type": "breakable", "hits": 2},
    "R": {"type": "breakable", "hits": 3, "owner": "CORAL"},
    "C": {"type": "breakable", "hits": 3, "owner": "CIAN"},
    "A": {"type": "breakable", "hits": 3, "owner": "AMBAR"},
    "V": {"type": "breakable", "hits": 3, "owner": "LIMA"},
    "1": {"type": "gate", "id": "gate_1", "hits": 2},
    "O": {
        "type": "oscillating_door",
        "id": "pulso_1",
        "axis": "horizontal",
        "direction": "center",
        "start_delay": 1.5,
        "move_duration": 1.4,
        "hold_open": 1.2,
        "hold_closed": 1.1,
        "initial_state": "open",
    },
    "X": {
        "type": "closing_door",
        "id": "cierre_1",
        "axis": "horizontal",
        "direction": "center",
        "start_delay": 4.5,
        "close_duration": 9.0,
    },
}

PALETTE_ITEMS: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("#", "Sólido", (58, 70, 102)),
    (".", "Aire", (22, 28, 44)),
    ("S", "Spawn", (86, 224, 158)),
    ("F", "Meta", (46, 204, 128)),
    ("B", "Break", (214, 122, 70)),
    ("1", "Gate", (74, 152, 255)),
    ("R", "Coral", RACER_PALETTE[0][1]),
    ("C", "Cian", RACER_PALETTE[1][1]),
    ("A", "Ambar", RACER_PALETTE[2][1]),
    ("V", "Lima", RACER_PALETTE[3][1]),
    ("O", "P.Interm", (130, 102, 255)),
    ("X", "P.Cierre", (220, 70, 90)),
    ("I", "Inspecc", (230, 234, 248)),
)


@dataclass
class _Button:
    rect: pygame.Rect
    label: str
    action: str
    bg: tuple[int, int, int] = BTN_BG
    active: bool = False


@dataclass
class _Particle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    life: float
    max_life: float
    color: tuple[int, int, int]


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = _clamp(t, 0.0, 1.0)
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def _load_font(size: int, bold: bool = False) -> pygame.font.Font:
    for name in ("dejavusans", "liberation sans", "arial", "helvetica"):
        try:
            p = pygame.font.match_font(name, bold=bold)
            if p:
                return pygame.font.Font(p, size)
        except Exception:
            continue
    f = pygame.font.Font(None, size)
    f.set_bold(bold)
    return f


def _blank_map_dict(width: int = 18, height: int = 24, name: str = "nuevo_mapa") -> dict[str, Any]:
    rows: list[str] = []
    for r in range(height):
        if r == 0 or r == height - 1:
            rows.append("#" * width)
        else:
            rows.append("#" + ("." * (width - 2)) + "#")

    # 4 spawns por defecto arriba y zona de meta abajo.
    sp_cols = [
        max(1, min(width - 2, int(round((i + 1) * (width - 1) / 5.0))))
        for i in range(4)
    ]
    sp_row = list(rows[min(2, height - 2)])
    for c in sp_cols:
        sp_row[c] = "S"
    rows[min(2, height - 2)] = "".join(sp_row)

    fin_r = max(2, height - 2)
    fin_row = list(rows[fin_r])
    for c in range(2, max(3, width - 2)):
        fin_row[c] = "F"
    rows[fin_r] = "".join(fin_row)

    legend = {k: dict(DEFAULT_TEMPLATE_LEGEND[k]) for k in ("#", ".", "S", "F", "B")}
    return {
        "name": name,
        "tile_size": 48,
        "grid": rows,
        "legend": legend,
        "overrides": {},
    }


class SquareRaceStudio:
    """Editor visual + simulador interactivo en tiempo real para square_race."""

    LEFT_W = 280
    RIGHT_W = 310
    STATUS_H = 36

    def __init__(self, initial_map: str | None = None, maps_dir: str = "maps") -> None:
        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("Square Race Studio — Editor & Simulador")

        self.win_w = 1380
        self.win_h = 860
        self.screen = pygame.display.set_mode(
            (self.win_w, self.win_h), pygame.RESIZABLE
        )
        self.clock = pygame.time.Clock()

        self.f_title = _load_font(20, bold=True)
        self.f_sec = _load_font(15, bold=True)
        self.f_body = _load_font(15, bold=False)
        self.f_bold = _load_font(15, bold=True)
        self.f_small = _load_font(13, bold=False)
        self.f_tiny = _load_font(12, bold=True)

        self.maps_dir = Path(maps_dir)
        self.maps_dir.mkdir(parents=True, exist_ok=True)

        # Estado de documento del mapa.
        self.current_path: Path | None = None
        self.map_name: str = "nuevo_mapa"
        self.tile_size: int = 48
        self.grid: list[list[str]] = []
        self.legend: dict[str, dict[str, Any]] = {}
        self.overrides: dict[str, dict[str, Any]] = {}
        self.validated_map: ValidatedMap | None = None
        self.validation_msg: str = ""
        self.validation_ok: bool = False

        # Estado del editor.
        self.mode: str = "edit"  # "edit" | "sim"
        self.tool: str = "#"
        self.brush_hits: int = 3
        self.selected_cell: tuple[int, int] | None = None
        self.hover_cell: tuple[int, int] | None = None
        self.painting_btn: int | None = None
        self.show_open_modal: bool = False
        self.available_maps: list[Path] = []
        self.status_flash: str = ""
        self.status_flash_timer: float = 0.0

        # Campos de texto editables.
        self.active_input: str | None = None
        self.input_values: dict[str, str] = {
            "seed": "12",
            "speed": "420",
            "filename": "arena_compact.json",
        }

        # Parámetros físicos ajustables en vivo.
        self.collider_shape: str = "circle"
        self.num_racers: int | None = None  # None = automático (cantidad de spawns)
        self.racer_size_ratio: float = 0.58
        self.elasticity: float = 1.0
        self.min_launch_deg: float = 40.0
        self.max_launch_deg: float = 140.0
        self.min_axis_component: float = 0.22
        self.hit_cooldown_steps: int = 10
        self.sim_speed_mult: float = 1.0

        # Estado de simulación en vivo.
        self.physics: RacePhysics | None = None
        self.paused: bool = False
        self.sim_accumulator: float = 0.0
        self.trails: dict[int, deque[tuple[float, float]]] = {}
        self.particles: list[_Particle] = []
        self.flash_blocks: dict[tuple[int, int], float] = {}
        self.shield_blocks: dict[tuple[int, int], float] = {}
        self.printed_finish: bool = False

        # Botones generados dinámicamente en cada frame.
        self.buttons: list[_Button] = []
        self.input_rects: dict[str, pygame.Rect] = {}
        self.canvas_rect = pygame.Rect(0, 0, 100, 100)
        self.map_draw_rect = pygame.Rect(0, 0, 100, 100)
        self.map_scale: float = 1.0

        # Cargar mapa inicial o crear uno en blanco.
        if initial_map and Path(initial_map).is_file():
            self._load_map_file(Path(initial_map))
        else:
            default_candidates = [
                self.maps_dir / "arena_compact.json",
                self.maps_dir / "demo_track.json",
            ]
            loaded = False
            for cand in default_candidates:
                if cand.is_file():
                    self._load_map_file(cand)
                    loaded = True
                    break
            if not loaded:
                self._apply_map_dict(_blank_map_dict(), path=self.maps_dir / "nuevo_mapa.json")

        self.running = True

    # ------------------------------------------------------------------
    # Mapa: carga, serialización, validación y edición
    # ------------------------------------------------------------------
    def _apply_map_dict(self, data: dict[str, Any], path: Path | None) -> None:
        self.map_name = str(data.get("name", "mapa"))
        self.tile_size = int(data.get("tile_size", 48))
        self.grid = [list(row) for row in data.get("grid", [])]
        self.legend = {k: dict(v) for k, v in data.get("legend", {}).items()}
        self.overrides = {k: dict(v) for k, v in data.get("overrides", {}).items()}
        self.current_path = path
        if path is not None:
            self.input_values["filename"] = path.name
        self.selected_cell = None
        self._revalidate()

    def _build_map_dict(self) -> dict[str, Any]:
        used_symbols = {ch for row in self.grid for ch in row}
        clean_legend = {
            k: dict(v) for k, v in self.legend.items() if k in used_symbols
        }
        # Garantizar al menos los símbolos base.
        for base in ("#", "."):
            if base in self.legend and base not in clean_legend:
                clean_legend[base] = dict(self.legend[base])

        h = len(self.grid)
        w = len(self.grid[0]) if h else 0
        clean_overrides: dict[str, dict[str, Any]] = {}
        for key, ov in self.overrides.items():
            try:
                r_s, c_s = key.split(",", 1)
                r, c = int(r_s), int(c_s)
            except ValueError:
                continue
            if not (0 <= r < h and 0 <= c < w):
                continue
            ch = self.grid[r][c]
            spec = clean_legend.get(ch)
            if not spec or spec.get("type") not in ("breakable", "gate"):
                continue
            if ov:
                clean_overrides[key] = dict(ov)

        return {
            "name": self.map_name.strip() or "mapa",
            "tile_size": self.tile_size,
            "grid": ["".join(row) for row in self.grid],
            "legend": clean_legend,
            "overrides": clean_overrides,
        }

    def _revalidate(self) -> bool:
        raw = self._build_map_dict()
        try:
            vmap = validate_map_dict(
                raw, source_path=str(self.current_path) if self.current_path else None
            )
            self.validated_map = vmap
            self.validation_ok = True
            self.validation_msg = (
                f"[OK] {vmap.name} ({vmap.width}x{vmap.height}) | "
                f"spawns={len(vmap.spawn_points)} doors={len(vmap.doors)}"
            )
            return True
        except MapValidationError as exc:
            self.validated_map = None
            self.validation_ok = False
            self.validation_msg = f"[ERROR] {exc}"
            return False

    def _load_map_file(self, path: Path) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            self._flash(f"No se pudo leer {path.name}: {exc}")
            return
        self._apply_map_dict(data, path=path)
        self._flash(f"Cargado: {path.name}")
        if self.mode == "sim" and self.validation_ok:
            self._start_simulation()

    def _save_map_file(self) -> None:
        if not self._revalidate():
            self._flash("Corrige el error de validación antes de guardar.")
            return
        fname = self.input_values["filename"].strip()
        if not fname:
            fname = f"{self.map_name or 'mapa'}.json"
        if not fname.endswith(".json"):
            fname += ".json"
        self.input_values["filename"] = fname
        target = self.maps_dir / fname
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = self._build_map_dict()
        raw["name"] = target.stem
        self.map_name = target.stem
        target.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.current_path = target
        self._revalidate()
        self._flash(f"Guardado en {target}")

    def _ensure_symbol_in_legend(self, sym: str) -> None:
        if sym not in self.legend and sym in DEFAULT_TEMPLATE_LEGEND:
            self.legend[sym] = dict(DEFAULT_TEMPLATE_LEGEND[sym])

    def _paint_cell(self, r: int, c: int, sym: str) -> None:
        h = len(self.grid)
        w = len(self.grid[0]) if h else 0
        if not (0 <= r < h and 0 <= c < w):
            return
        if sym == "I":
            self.selected_cell = (r, c)
            ch = self.grid[r][c]
            spec = self.legend.get(ch, {})
            if spec.get("type") in ("breakable", "gate"):
                key = f"{r},{c}"
                self.brush_hits = int(
                    self.overrides.get(key, {}).get("hits", spec.get("hits", 2))
                )
            return

        self._ensure_symbol_in_legend(sym)
        if self.grid[r][c] == sym:
            return
        self.grid[r][c] = sym
        key = f"{r},{c}"
        self.overrides.pop(key, None)
        self.selected_cell = (r, c)
        self._revalidate()

    def _resize_grid(self, dw: int, dh: int) -> None:
        h = len(self.grid)
        w = len(self.grid[0]) if h else 0
        nw = max(8, min(32, w + dw))
        nh = max(8, min(60, h + dh))
        if nw == w and nh == h:
            return

        # Reconstruir preservando el interior y cerrando bordes exteriores con '#'.
        new_grid: list[list[str]] = []
        for r in range(nh):
            row: list[str] = []
            for c in range(nw):
                if r == 0 or r == nh - 1 or c == 0 or c == nw - 1:
                    row.append("#")
                elif r < h - 1 and c < w - 1:
                    row.append(self.grid[r][c])
                else:
                    row.append(".")
            new_grid.append(row)
        self.grid = new_grid
        self._revalidate()
        self._flash(f"Tamaño: {nw}x{nh}")

    def _adjust_cell_hits(self, delta: int) -> None:
        if self.selected_cell is None:
            self.brush_hits = max(1, min(30, self.brush_hits + delta))
            return
        r, c = self.selected_cell
        ch = self.grid[r][c]
        spec = self.legend.get(ch, {})
        if spec.get("type") not in ("breakable", "gate"):
            self.brush_hits = max(1, min(30, self.brush_hits + delta))
            return
        key = f"{r},{c}"
        cur = int(self.overrides.get(key, {}).get("hits", spec.get("hits", 2)))
        nxt = max(1, min(30, cur + delta))
        self.brush_hits = nxt
        if nxt == int(spec.get("hits", 2)):
            self.overrides.pop(key, None)
        else:
            self.overrides.setdefault(key, {})["hits"] = nxt
        self._revalidate()

    def _active_door_spec(self) -> tuple[str, dict[str, Any]] | None:
        if self.tool in ("O", "X"):
            self._ensure_symbol_in_legend(self.tool)
            return self.tool, self.legend[self.tool]
        if self.selected_cell is not None:
            r, c = self.selected_cell
            ch = self.grid[r][c]
            spec = self.legend.get(ch)
            if spec and spec.get("type") in ("closing_door", "oscillating_door"):
                return ch, spec
        return None

    def _adjust_door_param(self, param: str, delta: float) -> None:
        active = self._active_door_spec()
        if active is None:
            return
        _sym, spec = active
        if param == "direction":
            axis = spec.get("axis") or "horizontal"
            choices = ("center", "left", "right") if axis == "horizontal" else ("center", "top", "bottom")
            cur = spec.get("direction", "center")
            idx = (choices.index(cur) + 1) % len(choices) if cur in choices else 0
            spec["direction"] = choices[idx]
        elif param == "start_delay":
            spec["start_delay"] = round(max(0.0, float(spec.get("start_delay", 0.0)) + delta), 1)
        elif param == "duration":
            key = "close_duration" if spec.get("type") == "closing_door" else "move_duration"
            spec[key] = round(max(0.3, float(spec.get(key, 1.5)) + delta), 1)
        elif param == "hold_open":
            spec["hold_open"] = round(max(0.0, float(spec.get("hold_open", 1.0)) + delta), 1)
        elif param == "hold_closed":
            spec["hold_closed"] = round(max(0.0, float(spec.get("hold_closed", 1.0)) + delta), 1)
        self._revalidate()

    # ------------------------------------------------------------------
    # Simulación en tiempo real
    # ------------------------------------------------------------------
    def _parse_int_input(self, key: str, default: int, lo: int, hi: int) -> int:
        raw = self.input_values.get(key, "").strip()
        try:
            val = int(raw)
        except ValueError:
            val = default
        val = max(lo, min(hi, val))
        self.input_values[key] = str(val)
        return val

    def _parse_float_input(self, key: str, default: float, lo: float, hi: float) -> float:
        raw = self.input_values.get(key, "").strip().replace(",", ".")
        try:
            val = float(raw)
        except ValueError:
            val = default
        val = max(lo, min(hi, val))
        self.input_values[key] = f"{val:.0f}" if key == "speed" else f"{val:.2f}"
        return val

    def _build_physics_config(self) -> PhysicsConfig:
        speed = self._parse_float_input("speed", 420.0, 80.0, 1200.0)
        return PhysicsConfig(
            dt=FIXED_DT,
            collider_shape=self.collider_shape,  # type: ignore[arg-type]
            target_speed=speed,
            racer_size_ratio=self.racer_size_ratio,
            elasticity=self.elasticity,
            min_launch_deg=self.min_launch_deg,
            max_launch_deg=min(170.0, max(self.min_launch_deg + 10.0, self.max_launch_deg)),
            min_axis_component=self.min_axis_component,
            hit_cooldown_steps=self.hit_cooldown_steps,
            num_racers=self.num_racers,
        )

    def _start_simulation(self) -> None:
        if not self._revalidate() or self.validated_map is None:
            self._flash("Mapa inválido: no se puede iniciar la simulación.")
            self.mode = "edit"
            return
        seed = self._parse_int_input("seed", 12, 0, 999_999_999)
        cfg = self._build_physics_config()
        self.physics = RacePhysics(self.validated_map, seed=seed, config=cfg)
        self.mode = "sim"
        self.paused = False
        self.sim_accumulator = 0.0
        self.printed_finish = False
        self.trails = {r.racer_id: deque(maxlen=16) for r in self.physics.racers}
        self.particles.clear()
        self.flash_blocks.clear()
        self.shield_blocks.clear()

    def _process_sim_events(self, events: list[PhysicsEvent]) -> None:
        rng = random.Random(self.physics.step_index if self.physics else 0)
        for ev in events:
            if ev.kind == "block_hit" and ev.row is not None and ev.col is not None:
                self.flash_blocks[(ev.row, ev.col)] = 1.0
                for _ in range(4):
                    ang = rng.uniform(0.0, math.tau)
                    spd = rng.uniform(80.0, 220.0)
                    self.particles.append(
                        _Particle(ev.x, ev.y, math.cos(ang) * spd, math.sin(ang) * spd, 4.0, 0.22, 0.22, ev.color)
                    )
            elif ev.kind == "block_blocked" and ev.row is not None and ev.col is not None:
                self.shield_blocks[(ev.row, ev.col)] = 1.0
            elif ev.kind == "block_break":
                if ev.row is not None and ev.col is not None:
                    self.flash_blocks.pop((ev.row, ev.col), None)
                    self.shield_blocks.pop((ev.row, ev.col), None)
                for _ in range(10):
                    ang = rng.uniform(0.0, math.tau)
                    spd = rng.uniform(100.0, 320.0)
                    self.particles.append(
                        _Particle(ev.x, ev.y, math.cos(ang) * spd, math.sin(ang) * spd, 6.5, 0.38, 0.38, ev.color)
                    )
            elif ev.kind == "racer_finish" and ev.rank == 1:
                for _ in range(18):
                    ang = rng.uniform(-math.pi, 0.0)
                    spd = rng.uniform(120.0, 360.0)
                    self.particles.append(
                        _Particle(ev.x, ev.y, math.cos(ang) * spd, math.sin(ang) * spd, 7.0, 0.75, 0.75, ev.color)
                    )

    def _step_sim_once(self) -> None:
        if self.physics is None:
            return
        events = self.physics.step_frame(substeps=DEFAULT_SUBSTEPS_PER_FRAME)
        self._process_sim_events(events)
        for r in self.physics.racers:
            self.trails[r.racer_id].append((r.x, r.y))

        if self.physics.is_race_finished and not self.printed_finish:
            self.printed_finish = True
            s = self.physics.build_summary()
            print(
                f"[FIN] mapa={s.map_name} seed={s.seed} ganador={s.winner_name} "
                f"t={s.duration_seconds:.2f}s rebotes={s.total_bounces} "
                f"lead_changes={s.lead_changes} speed={self.physics.config.target_speed:.0f}"
            )

    def _update(self, dt: float) -> None:
        if self.status_flash_timer > 0.0:
            self.status_flash_timer = max(0.0, self.status_flash_timer - dt)

        if self.mode == "sim" and self.physics is not None:
            if not self.paused:
                self.sim_accumulator = min(0.12, self.sim_accumulator + dt * self.sim_speed_mult)
                frame_step = 1.0 / 60.0
                while self.sim_accumulator >= frame_step:
                    self._step_sim_once()
                    self.sim_accumulator -= frame_step

            # Decaimiento visual de flashes y partículas.
            for d in (self.flash_blocks, self.shield_blocks):
                dead = [k for k, v in d.items() if v - dt * 8.0 <= 0.0]
                for k in d:
                    d[k] -= dt * 8.0
                for k in dead:
                    d.pop(k, None)

            alive: list[_Particle] = []
            for p in self.particles:
                p.life -= dt
                if p.life > 0.0:
                    p.x += p.vx * dt
                    p.y += p.vy * dt
                    alive.append(p)
            self.particles = alive

    def _flash(self, msg: str, seconds: float = 3.0) -> None:
        self.status_flash = msg
        self.status_flash_timer = seconds

    # ------------------------------------------------------------------
    # Acciones de botones
    # ------------------------------------------------------------------
    def _handle_action(self, action: str) -> None:
        if action == "mode_edit":
            self.mode = "edit"
            self.paused = False
        elif action == "mode_sim":
            self._start_simulation()
        elif action == "new_map":
            self._apply_map_dict(_blank_map_dict(), path=self.maps_dir / "nuevo_mapa.json")
            self.mode = "edit"
            self._flash("Nuevo mapa en blanco creado.")
        elif action == "save_map":
            self._save_map_file()
        elif action == "open_map":
            self.available_maps = sorted(self.maps_dir.glob("*.json"))
            self.show_open_modal = not self.show_open_modal
        elif action == "close_modal":
            self.show_open_modal = False
        elif action.startswith("load_idx:"):
            idx = int(action.split(":", 1)[1])
            if 0 <= idx < len(self.available_maps):
                self._load_map_file(self.available_maps[idx])
            self.show_open_modal = False
        elif action.startswith("tool:"):
            self.tool = action.split(":", 1)[1]
        elif action == "w_dec":
            self._resize_grid(-1, 0)
        elif action == "w_inc":
            self._resize_grid(1, 0)
        elif action == "h_dec":
            self._resize_grid(0, -1)
        elif action == "h_inc":
            self._resize_grid(0, 1)
        elif action == "hits_dec":
            self._adjust_cell_hits(-1)
        elif action == "hits_inc":
            self._adjust_cell_hits(1)
        elif action == "door_delay_dec":
            self._adjust_door_param("start_delay", -0.5)
        elif action == "door_delay_inc":
            self._adjust_door_param("start_delay", 0.5)
        elif action == "door_dur_dec":
            self._adjust_door_param("duration", -0.5)
        elif action == "door_dur_inc":
            self._adjust_door_param("duration", 0.5)
        elif action == "door_ho_dec":
            self._adjust_door_param("hold_open", -0.3)
        elif action == "door_ho_inc":
            self._adjust_door_param("hold_open", 0.3)
        elif action == "door_hc_dec":
            self._adjust_door_param("hold_closed", -0.3)
        elif action == "door_hc_inc":
            self._adjust_door_param("hold_closed", 0.3)
        elif action == "door_dir":
            self._adjust_door_param("direction", 0.0)
        elif action == "seed_dec":
            s = self._parse_int_input("seed", 12, 0, 999_999_999)
            self.input_values["seed"] = str(max(0, s - 1))
            if self.mode == "sim":
                self._start_simulation()
        elif action == "seed_inc":
            s = self._parse_int_input("seed", 12, 0, 999_999_999)
            self.input_values["seed"] = str(s + 1)
            if self.mode == "sim":
                self._start_simulation()
        elif action == "seed_rnd":
            self.input_values["seed"] = str(random.randint(1, 99999))
            if self.mode == "sim":
                self._start_simulation()
        elif action == "spd_dec":
            v = self._parse_float_input("speed", 420.0, 80.0, 1200.0)
            self.input_values["speed"] = f"{max(80.0, v - 20.0):.0f}"
        elif action == "spd_inc":
            v = self._parse_float_input("speed", 420.0, 80.0, 1200.0)
            self.input_values["speed"] = f"{min(1200.0, v + 20.0):.0f}"
        elif action == "collider_circle":
            self.collider_shape = "circle"
        elif action == "collider_square":
            self.collider_shape = "square"
        elif action == "racers_dec":
            cur = self.num_racers if self.num_racers is not None else 4
            self.num_racers = None if cur <= 1 else cur - 1
        elif action == "racers_inc":
            cur = self.num_racers if self.num_racers is not None else 0
            self.num_racers = min(8, cur + 1)
        elif action == "size_dec":
            self.racer_size_ratio = round(max(0.32, self.racer_size_ratio - 0.02), 2)
        elif action == "size_inc":
            self.racer_size_ratio = round(min(0.86, self.racer_size_ratio + 0.02), 2)
        elif action == "ela_dec":
            self.elasticity = round(max(0.50, self.elasticity - 0.05), 2)
        elif action == "ela_inc":
            self.elasticity = round(min(1.05, self.elasticity + 0.05), 2)
        elif action == "ang_lo_dec":
            self.min_launch_deg = max(10.0, self.min_launch_deg - 5.0)
        elif action == "ang_lo_inc":
            self.min_launch_deg = min(self.max_launch_deg - 10.0, self.min_launch_deg + 5.0)
        elif action == "ang_hi_dec":
            self.max_launch_deg = max(self.min_launch_deg + 10.0, self.max_launch_deg - 5.0)
        elif action == "ang_hi_inc":
            self.max_launch_deg = min(170.0, self.max_launch_deg + 5.0)
        elif action == "axis_dec":
            self.min_axis_component = round(max(0.05, self.min_axis_component - 0.02), 2)
        elif action == "axis_inc":
            self.min_axis_component = round(min(0.45, self.min_axis_component + 0.02), 2)
        elif action == "cd_dec":
            self.hit_cooldown_steps = max(1, self.hit_cooldown_steps - 2)
        elif action == "cd_inc":
            self.hit_cooldown_steps = min(40, self.hit_cooldown_steps + 2)
        elif action.startswith("simspd:"):
            self.sim_speed_mult = float(action.split(":", 1)[1])
        elif action == "sim_pause":
            self.paused = not self.paused
        elif action == "sim_step":
            if self.mode == "sim" and self.physics is not None:
                self.paused = True
                self._step_sim_once()
        elif action == "sim_restart":
            self._start_simulation()

    # ------------------------------------------------------------------
    # Eventos de entrada
    # ------------------------------------------------------------------
    def _screen_to_grid(self, pos: tuple[int, int]) -> tuple[int, int] | None:
        if not self.map_draw_rect.collidepoint(pos):
            return None
        h = len(self.grid)
        w = len(self.grid[0]) if h else 0
        if h == 0 or w == 0:
            return None
        cell_px = self.map_draw_rect.w / w
        c = int((pos[0] - self.map_draw_rect.x) // cell_px)
        r = int((pos[1] - self.map_draw_rect.y) // cell_px)
        if 0 <= r < h and 0 <= c < w:
            return r, c
        return None

    def _handle_events(self) -> None:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
                return

            if ev.type == pygame.VIDEORESIZE:
                self.win_w = max(1120, ev.w)
                self.win_h = max(700, ev.h)
                self.screen = pygame.display.set_mode((self.win_w, self.win_h), pygame.RESIZABLE)
                continue

            if ev.type == pygame.TEXTINPUT and self.active_input is not None:
                cur = self.input_values[self.active_input]
                if self.active_input == "filename":
                    if len(cur) < 40:
                        self.input_values[self.active_input] = cur + ev.text
                else:
                    allowed = "0123456789" if self.active_input == "seed" else "0123456789."
                    if all(ch in allowed for ch in ev.text) and len(cur) < 10:
                        self.input_values[self.active_input] = cur + ev.text
                continue

            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    self.active_input = None
                    self.show_open_modal = False
                    continue

                if self.active_input is not None:
                    if ev.key == pygame.K_BACKSPACE:
                        self.input_values[self.active_input] = self.input_values[self.active_input][:-1]
                    elif ev.key == pygame.K_RETURN:
                        key = self.active_input
                        self.active_input = None
                        if key in ("seed", "speed") and self.mode == "sim":
                            self._start_simulation()
                    continue

                mods = pygame.key.get_mods()
                if ev.key == pygame.K_s and (mods & pygame.KMOD_CTRL):
                    self._save_map_file()
                elif ev.key == pygame.K_SPACE:
                    if self.mode == "edit":
                        self._start_simulation()
                    else:
                        self.mode = "edit"
                elif ev.key == pygame.K_r:
                    self._start_simulation()
                elif ev.key == pygame.K_p and self.mode == "sim":
                    self.paused = not self.paused
                elif ev.key == pygame.K_n and self.mode == "sim":
                    self.paused = True
                    self._step_sim_once()
                elif ev.key == pygame.K_g:
                    self.input_values["seed"] = str(random.randint(1, 99999))
                    self._start_simulation()
                elif self.mode == "edit":
                    key_char = ev.unicode.upper()
                    hotkey_map = {
                        "1": "#", "2": ".", "3": "S", "4": "F",
                        "5": "B", "6": "1", "7": "R", "8": "C",
                        "9": "A", "0": "V", "O": "O", "X": "X", "I": "I",
                    }
                    if key_char in hotkey_map:
                        self.tool = hotkey_map[key_char]
                continue

            if ev.type == pygame.MOUSEBUTTONDOWN:
                pos = ev.pos
                # Inputs de texto.
                clicked_input = None
                for key, rect in self.input_rects.items():
                    if rect.collidepoint(pos):
                        clicked_input = key
                        break
                self.active_input = clicked_input

                # Botones (si el modal está abierto, solo escuchar el modal).
                clicked_btn = None
                for btn in reversed(self.buttons):
                    if btn.rect.collidepoint(pos):
                        clicked_btn = btn
                        break
                if clicked_btn is not None:
                    if ev.button == 1:
                        self._handle_action(clicked_btn.action)
                    continue

                if self.show_open_modal:
                    self.show_open_modal = False
                    continue

                if self.mode == "edit" and self.canvas_rect.collidepoint(pos):
                    cell = self._screen_to_grid(pos)
                    if cell is not None and ev.button in (1, 3):
                        self.painting_btn = ev.button
                        sym = "." if ev.button == 3 else self.tool
                        self._paint_cell(cell[0], cell[1], sym)

            elif ev.type == pygame.MOUSEBUTTONUP:
                self.painting_btn = None

            elif ev.type == pygame.MOUSEMOTION:
                self.hover_cell = self._screen_to_grid(ev.pos)
                if self.mode == "edit" and self.painting_btn is not None and self.hover_cell is not None:
                    if self.tool != "I":
                        sym = "." if self.painting_btn == 3 else self.tool
                        self._paint_cell(self.hover_cell[0], self.hover_cell[1], sym)

    # ------------------------------------------------------------------
    # Renderizado de paneles, editor y simulación en vivo
    # ------------------------------------------------------------------
    def _add_btn(
        self,
        rect: pygame.Rect,
        label: str,
        action: str,
        bg: tuple[int, int, int] = BTN_BG,
        active: bool = False,
    ) -> None:
        self.buttons.append(_Button(rect=rect, label=label, action=action, bg=bg, active=active))

    def _draw_button(self, btn: _Button, mouse_pos: tuple[int, int]) -> None:
        hover = btn.rect.collidepoint(mouse_pos)
        col = BTN_ACCENT if btn.active else (BTN_HOVER if hover else btn.bg)
        pygame.draw.rect(self.screen, col, btn.rect, border_radius=7)
        rim = (195, 220, 255) if btn.active else (76, 92, 128)
        pygame.draw.rect(self.screen, rim, btn.rect, width=1, border_radius=7)
        txt = self.f_small.render(btn.label, True, TEXT_MAIN)
        self.screen.blit(txt, txt.get_rect(center=btn.rect.center))

    def _draw_input(self, key: str, rect: pygame.Rect) -> None:
        self.input_rects[key] = rect
        focused = self.active_input == key
        pygame.draw.rect(self.screen, INPUT_BG, rect, border_radius=6)
        pygame.draw.rect(
            self.screen,
            INPUT_ACTIVE if focused else PANEL_BORDER,
            rect,
            width=2 if focused else 1,
            border_radius=6,
        )
        val = self.input_values[key]
        if focused:
            val += "|"
        txt = self.f_small.render(val, True, TEXT_MAIN)
        self.screen.blit(txt, txt.get_rect(midleft=(rect.x + 8, rect.centery)))

    def _draw_stepper_row(
        self, x: int, y: int, w: int, label: str, val_text: str, act_dec: str, act_inc: str
    ) -> int:
        lbl = self.f_small.render(label, True, TEXT_DIM)
        self.screen.blit(lbl, (x, y + 6))
        bw = 28
        r_inc = pygame.Rect(x + w - bw, y, bw, 26)
        r_dec = pygame.Rect(x + w - bw * 2 - 58, y, bw, 26)
        v_surf = self.f_bold.render(val_text, True, TEXT_MAIN)
        self.screen.blit(v_surf, v_surf.get_rect(center=(r_dec.right + 29, y + 13)))
        self._add_btn(r_dec, "-", act_dec)
        self._add_btn(r_inc, "+", act_inc)
        return y + 32

    def _draw_left_panel(self) -> None:
        panel = pygame.Rect(0, 0, self.LEFT_W, self.win_h - self.STATUS_H)
        pygame.draw.rect(self.screen, PANEL_BG, panel)
        pygame.draw.line(self.screen, PANEL_BORDER, (self.LEFT_W, 0), (self.LEFT_W, panel.bottom), 1)

        x = 14
        w = self.LEFT_W - 28
        y = 14

        t = self.f_title.render("SQUARE RACE STUDIO", True, TEXT_MAIN)
        self.screen.blit(t, (x, y))
        y += 34

        hw = (w - 8) // 2
        self._add_btn(
            pygame.Rect(x, y, hw, 32), "EDITAR", "mode_edit",
            active=(self.mode == "edit"),
        )
        self._add_btn(
            pygame.Rect(x + hw + 8, y, hw, 32), "SIMULAR", "mode_sim",
            bg=BTN_SUCCESS, active=(self.mode == "sim"),
        )
        y += 44

        # Archivo JSON.
        self.screen.blit(self.f_sec.render("ARCHIVO DEL MAPA", True, TEXT_DIM), (x, y))
        y += 20
        self._draw_input("filename", pygame.Rect(x, y, w, 28))
        y += 34
        tw = (w - 12) // 3
        self._add_btn(pygame.Rect(x, y, tw, 28), "NUEVO", "new_map")
        self._add_btn(pygame.Rect(x + tw + 6, y, tw, 28), "ABRIR", "open_map")
        self._add_btn(pygame.Rect(x + (tw + 6) * 2, y, tw, 28), "GUARDAR", "save_map", bg=(42, 128, 86))
        y += 40

        # Tamaño de matriz.
        gh = len(self.grid)
        gw = len(self.grid[0]) if gh else 0
        self.screen.blit(self.f_sec.render("DIMENSIONES", True, TEXT_DIM), (x, y))
        y += 22
        y = self._draw_stepper_row(x, y, w, "Ancho (cols)", str(gw), "w_dec", "w_inc")
        y = self._draw_stepper_row(x, y, w, "Alto (filas)", str(gh), "h_dec", "h_inc")
        y += 8

        # Paleta de tiles.
        self.screen.blit(self.f_sec.render("PALETA DE BLOQUES", True, TEXT_DIM), (x, y))
        y += 22
        pw = (w - 8) // 2
        for idx, (sym, label, color) in enumerate(PALETTE_ITEMS):
            col_i = idx % 2
            row_i = idx // 2
            bx = x + col_i * (pw + 8)
            by = y + row_i * 34
            rect = pygame.Rect(bx, by, pw, 28)
            self._add_btn(rect, f"{sym}  {label}", f"tool:{sym}", active=(self.tool == sym))
            # Muestrario de color.
            sw = pygame.Rect(bx + 6, by + 6, 16, 16)
            pygame.draw.rect(self.screen, color, sw, border_radius=4)
            pygame.draw.rect(self.screen, (15, 18, 28), sw, width=1, border_radius=4)

        rows_used = (len(PALETTE_ITEMS) + 1) // 2
        y += rows_used * 34 + 14

        # Inspector de celda / override de hits.
        self.screen.blit(self.f_sec.render("PROPIEDADES / OVERRIDE", True, TEXT_DIM), (x, y))
        y += 22
        sel_text = "Celda: ninguna"
        if self.selected_cell is not None:
            sr, sc = self.selected_cell
            sch = self.grid[sr][sc] if 0 <= sr < gh and 0 <= sc < gw else "?"
            sel_text = f"Celda ({sr},{sc}) -> '{sch}'"
        self.screen.blit(self.f_small.render(sel_text, True, TEXT_MAIN), (x, y))
        y += 22
        y = self._draw_stepper_row(x, y, w, "Durabilidad (hits)", str(self.brush_hits), "hits_dec", "hits_inc")

        # Inspector contextual de puertas.
        door_active = self._active_door_spec()
        if door_active is not None:
            dsym, dspec = door_active
            dtype = "Solo cierre" if dspec.get("type") == "closing_door" else "Intermitente"
            y += 6
            self.screen.blit(self.f_sec.render(f"PUERTA '{dsym}' ({dtype})", True, TEXT_WARN), (x, y))
            y += 22
            y = self._draw_stepper_row(
                x, y, w, "Delay inicio (s)", f"{dspec.get('start_delay', 0):.1f}",
                "door_delay_dec", "door_delay_inc",
            )
            dur_val = (
                dspec.get("close_duration", 3.0)
                if dspec.get("type") == "closing_door"
                else dspec.get("move_duration", 1.5)
            )
            y = self._draw_stepper_row(
                x, y, w, "Duración mov (s)", f"{dur_val:.1f}",
                "door_dur_dec", "door_dur_inc",
            )
            if dspec.get("type") == "oscillating_door":
                y = self._draw_stepper_row(
                    x, y, w, "Pausa abierta (s)", f"{dspec.get('hold_open', 1.0):.1f}",
                    "door_ho_dec", "door_ho_inc",
                )
                y = self._draw_stepper_row(
                    x, y, w, "Pausa cerrada (s)", f"{dspec.get('hold_closed', 1.0):.1f}",
                    "door_hc_dec", "door_hc_inc",
                )
            self._add_btn(
                pygame.Rect(x, y, w, 26),
                f"Dirección: {dspec.get('direction', 'center')}",
                "door_dir",
            )

    def _draw_right_panel(self) -> None:
        rx = self.win_w - self.RIGHT_W
        panel = pygame.Rect(rx, 0, self.RIGHT_W, self.win_h - self.STATUS_H)
        pygame.draw.rect(self.screen, PANEL_BG, panel)
        pygame.draw.line(self.screen, PANEL_BORDER, (rx, 0), (rx, panel.bottom), 1)

        x = rx + 14
        w = self.RIGHT_W - 28
        y = 14

        self.screen.blit(self.f_sec.render("PARÁMETROS DE SIMULACIÓN", True, TEXT_DIM), (x, y))
        y += 24

        # Seed row.
        self.screen.blit(self.f_small.render("Seed", True, TEXT_DIM), (x, y + 5))
        self._draw_input("seed", pygame.Rect(x + 48, y, 108, 28))
        self._add_btn(pygame.Rect(x + 162, y, 28, 28), "-", "seed_dec")
        self._add_btn(pygame.Rect(x + 194, y, 28, 28), "+", "seed_inc")
        self._add_btn(pygame.Rect(x + 226, y, 56, 28), "RND", "seed_rnd", bg=(64, 78, 118))
        y += 38

        # Velocidad row.
        self.screen.blit(self.f_small.render("Vel (px/s)", True, TEXT_DIM), (x, y + 5))
        self._draw_input("speed", pygame.Rect(x + 76, y, 80, 28))
        self._add_btn(pygame.Rect(x + 162, y, 58, 28), "-20", "spd_dec")
        self._add_btn(pygame.Rect(x + 224, y, 58, 28), "+20", "spd_inc")
        y += 38

        # Colisionador.
        hw = (w - 8) // 2
        self._add_btn(
            pygame.Rect(x, y, hw, 28), "CÍRCULO", "collider_circle",
            active=(self.collider_shape == "circle"),
        )
        self._add_btn(
            pygame.Rect(x + hw + 8, y, hw, 28), "CUADRADO", "collider_square",
            active=(self.collider_shape == "square"),
        )
        y += 38

        racers_lbl = "AUTO" if self.num_racers is None else str(self.num_racers)
        y = self._draw_stepper_row(x, y, w, "Corredores", racers_lbl, "racers_dec", "racers_inc")
        y = self._draw_stepper_row(x, y, w, "Tamaño cubo", f"{self.racer_size_ratio:.2f}", "size_dec", "size_inc")
        y = self._draw_stepper_row(x, y, w, "Elasticidad", f"{self.elasticity:.2f}", "ela_dec", "ela_inc")
        y = self._draw_stepper_row(x, y, w, "Ángulo mín°", f"{self.min_launch_deg:.0f}", "ang_lo_dec", "ang_lo_inc")
        y = self._draw_stepper_row(x, y, w, "Ángulo máx°", f"{self.max_launch_deg:.0f}", "ang_hi_dec", "ang_hi_inc")
        y = self._draw_stepper_row(x, y, w, "Min eje", f"{self.min_axis_component:.2f}", "axis_dec", "axis_inc")
        y = self._draw_stepper_row(x, y, w, "Cooldown golpe", str(self.hit_cooldown_steps), "cd_dec", "cd_inc")
        y += 6

        # Multiplicador velocidad reproducción.
        self.screen.blit(self.f_small.render("Velocidad vista previa", True, TEXT_DIM), (x, y))
        y += 20
        spds = (0.5, 1.0, 2.0, 4.0)
        sw = (w - 12) // 4
        for i, m in enumerate(spds):
            lbl = f"{m:g}x"
            self._add_btn(
                pygame.Rect(x + i * (sw + 4), y, sw, 26),
                lbl,
                f"simspd:{m}",
                active=(abs(self.sim_speed_mult - m) < 0.01),
            )
        y += 38

        # Controles de reproducción.
        self._add_btn(
            pygame.Rect(x, y, w, 34),
            "PROBAR / REINICIAR (R)",
            "sim_restart",
            bg=BTN_SUCCESS,
        )
        y += 40
        hw = (w - 8) // 2
        self._add_btn(
            pygame.Rect(x, y, hw, 30),
            "REANUDAR" if self.paused else "PAUSA (P)",
            "sim_pause",
            bg=(176, 128, 42) if self.paused else BTN_BG,
        )
        self._add_btn(pygame.Rect(x + hw + 8, y, hw, 30), "+1 FRAME (N)", "sim_step")
        y += 44

        # Telemetría en vivo.
        pygame.draw.line(self.screen, PANEL_BORDER, (x, y), (x + w, y), 1)
        y += 12
        self.screen.blit(self.f_sec.render("TELEMETRÍA EN VIVO", True, TEXT_DIM), (x, y))
        y += 24

        if self.physics is None:
            self.screen.blit(
                self.f_small.render("Pulsa SPACE o SIMULAR para probar.", True, TEXT_DIM),
                (x, y),
            )
            return

        phys = self.physics
        mins = int(phys.sim_time // 60)
        secs = phys.sim_time % 60
        total_b = phys.wall_bounces_count + phys.block_bounces_count + phys.racer_bounces_count
        stats = [
            f"Tiempo:  {mins:02d}:{secs:04.1f}",
            f"Rebotes: {total_b}   |   Rotos: {phys.blocks_broken_count}",
            f"Cambios líder: {phys.lead_changes}",
        ]
        for line in stats:
            self.screen.blit(self.f_small.render(line, True, TEXT_MAIN), (x, y))
            y += 20
        y += 8

        standings = phys.get_standings()
        for idx, racer in enumerate(standings[:8]):
            row_r = pygame.Rect(x, y, w, 26)
            bg = (36, 48, 74) if idx == 0 else CARD_BG
            pygame.draw.rect(self.screen, bg, row_r, border_radius=6)
            pygame.draw.rect(self.screen, racer.color, (x + 6, y + 6, 14, 14), border_radius=4)
            self.screen.blit(
                self.f_tiny.render(f"{idx + 1}. {racer.name}", True, TEXT_MAIN),
                (x + 26, y + 6),
            )
            if racer.finished and racer.finish_time is not None:
                rt = f"{racer.finish_time:.2f}s"
                col = racer.color
            else:
                rt = f"{racer.total_bounces} reb"
                col = TEXT_DIM
            rs = self.f_tiny.render(rt, True, col)
            self.screen.blit(rs, rs.get_rect(midright=(row_r.right - 8, row_r.centery)))
            y += 30

        if phys.is_race_finished:
            y += 6
            done_r = pygame.Rect(x, y, w, 34)
            pygame.draw.rect(self.screen, (28, 92, 62), done_r, border_radius=8)
            pygame.draw.rect(self.screen, TEXT_OK, done_r, width=1, border_radius=8)
            dt_surf = self.f_bold.render("¡CARRERA TERMINADA!", True, TEXT_OK)
            self.screen.blit(dt_surf, dt_surf.get_rect(center=done_r.center))

    def _compute_canvas_transform(self, cols: int, rows: int) -> None:
        self.canvas_rect = pygame.Rect(
            self.LEFT_W, 0, self.win_w - self.LEFT_W - self.RIGHT_W, self.win_h - self.STATUS_H
        )
        pad = 24
        avail_w = max(50, self.canvas_rect.w - pad * 2)
        avail_h = max(50, self.canvas_rect.h - pad * 2)
        pw = max(1, cols * self.tile_size)
        ph = max(1, rows * self.tile_size)
        self.map_scale = min(avail_w / pw, avail_h / ph)
        dw = int(round(pw * self.map_scale))
        dh = int(round(ph * self.map_scale))
        dx = self.canvas_rect.x + (self.canvas_rect.w - dw) // 2
        dy = self.canvas_rect.y + (self.canvas_rect.h - dh) // 2
        self.map_draw_rect = pygame.Rect(dx, dy, dw, dh)

    def _draw_edit_canvas(self) -> None:
        rows = len(self.grid)
        cols = len(self.grid[0]) if rows else 0
        self._compute_canvas_transform(cols, rows)
        pygame.draw.rect(self.screen, UI_BG, self.canvas_rect)
        pygame.draw.rect(self.screen, (17, 22, 34), self.map_draw_rect, border_radius=6)

        if rows == 0 or cols == 0:
            return
        cell_px = self.map_draw_rect.w / cols
        ox, oy = self.map_draw_rect.x, self.map_draw_rect.y

        for r in range(rows):
            for c in range(cols):
                sym = self.grid[r][c]
                spec = self.legend.get(sym, {"type": "air"})
                t_type = spec.get("type", "air")
                rect = pygame.Rect(
                    int(round(ox + c * cell_px)),
                    int(round(oy + r * cell_px)),
                    int(round(cell_px)) + 1,
                    int(round(cell_px)) + 1,
                )

                if t_type == "solid":
                    pygame.draw.rect(self.screen, (44, 54, 78), rect)
                    pygame.draw.rect(self.screen, (72, 86, 118), rect, 1)
                elif t_type == "air":
                    pygame.draw.rect(self.screen, (26, 33, 50), rect, 1)
                elif t_type == "spawn":
                    pygame.draw.rect(self.screen, (28, 72, 56), rect)
                    pygame.draw.circle(self.screen, (88, 232, 160), rect.center, max(4, int(cell_px * 0.28)))
                elif t_type == "finish":
                    col = (46, 206, 130) if (r + c) % 2 == 0 else (24, 54, 48)
                    pygame.draw.rect(self.screen, col, rect)
                elif t_type == "gate":
                    inner = rect.inflate(-2, -2)
                    pygame.draw.rect(self.screen, (74, 152, 255), inner, border_radius=4)
                    hits = self.overrides.get(f"{r},{c}", {}).get("hits", spec.get("hits", 1))
                    t = self.f_tiny.render(str(hits), True, (255, 255, 255))
                    self.screen.blit(t, t.get_rect(center=rect.center))
                elif t_type == "breakable":
                    inner = rect.inflate(-2, -2)
                    owner_name = spec.get("owner")
                    owner_idx = OWNER_PALETTE_INDEX.get(str(owner_name).upper()) if owner_name else None
                    base_col = (
                        _mix(RACER_PALETTE[owner_idx][1], (18, 22, 32), 0.25)
                        if owner_idx is not None
                        else (214, 122, 70)
                    )
                    pygame.draw.rect(self.screen, base_col, inner, border_radius=4)
                    if owner_idx is not None:
                        pygame.draw.rect(
                            self.screen, RACER_PALETTE[owner_idx][1], inner, width=2, border_radius=4
                        )
                    hits = self.overrides.get(f"{r},{c}", {}).get("hits", spec.get("hits", 1))
                    t = self.f_tiny.render(str(hits), True, (255, 255, 255))
                    self.screen.blit(t, t.get_rect(center=rect.center))
                elif t_type == "oscillating_door":
                    inner = rect.inflate(-2, -4)
                    pygame.draw.rect(self.screen, (124, 98, 248), inner, border_radius=4)
                    t = self.f_tiny.render("O", True, (255, 255, 255))
                    self.screen.blit(t, t.get_rect(center=rect.center))
                elif t_type == "closing_door":
                    inner = rect.inflate(-2, -4)
                    pygame.draw.rect(self.screen, (218, 70, 88), inner, border_radius=4)
                    t = self.f_tiny.render("X", True, (255, 255, 255))
                    self.screen.blit(t, t.get_rect(center=rect.center))

                # Resaltar borde exterior abierto en rojo.
                if (r in (0, rows - 1) or c in (0, cols - 1)) and t_type != "solid":
                    pygame.draw.rect(self.screen, TEXT_ERR, rect, width=2)

        if self.selected_cell is not None:
            sr, sc = self.selected_cell
            if 0 <= sr < rows and 0 <= sc < cols:
                srect = pygame.Rect(
                    int(round(ox + sc * cell_px)),
                    int(round(oy + sr * cell_px)),
                    int(round(cell_px)) + 1,
                    int(round(cell_px)) + 1,
                )
                pygame.draw.rect(self.screen, TEXT_WARN, srect, width=2)

        if self.hover_cell is not None:
            hr, hc = self.hover_cell
            hrect = pygame.Rect(
                int(round(ox + hc * cell_px)),
                int(round(oy + hr * cell_px)),
                int(round(cell_px)) + 1,
                int(round(cell_px)) + 1,
            )
            pygame.draw.rect(self.screen, (255, 255, 255), hrect, width=2)

    def _draw_sim_canvas(self) -> None:
        if self.physics is None:
            self._draw_edit_canvas()
            return
        phys = self.physics
        vmap = phys.vmap
        self._compute_canvas_transform(vmap.width, vmap.height)
        pygame.draw.rect(self.screen, UI_BG, self.canvas_rect)
        pygame.draw.rect(self.screen, (17, 22, 34), self.map_draw_rect, border_radius=8)

        s = self.map_scale
        ox, oy = self.map_draw_rect.x, self.map_draw_rect.y

        # Zonas de meta.
        for rect in phys.finish_rects:
            rx = int(round(ox + rect.x * s))
            ry = int(round(oy + rect.y * s))
            rw = int(round(rect.w * s))
            rh = int(round(rect.h * s))
            sub = max(8, int(round(vmap.tile_size * s * 0.5)))
            for yy in range(0, rh, sub):
                for xx in range(0, rw, sub):
                    col = (46, 214, 134) if ((xx // sub) + (yy // sub)) % 2 == 0 else (24, 38, 38)
                    pygame.draw.rect(
                        self.screen, col, (rx + xx, ry + yy, min(sub, rw - xx), min(sub, rh - yy))
                    )

        # Puertas dinámicas (carril + hojas deslizantes).
        for door in phys.doors:
            dx = int(round(ox + door.x * s))
            dy = int(round(oy + door.y * s))
            dw = max(4, int(round(door.w * s)))
            dh = max(4, int(round(door.h * s)))
            is_closing = door.spec.door_type == "closing_door"
            body_col = (220, 70, 90) if is_closing else (130, 102, 255)
            rim_col = (255, 175, 185) if is_closing else (210, 198, 255)
            pygame.draw.rect(self.screen, (28, 34, 52), (dx, dy, dw, dh), border_radius=4)
            for lx, ly, lw, lh in door.leaf_rects:
                if lw < 2 or lh < 2:
                    continue
                lr = pygame.Rect(
                    int(round(ox + lx * s)),
                    int(round(oy + ly * s)),
                    max(3, int(round(lw * s))),
                    max(3, int(round(lh * s))),
                )
                pygame.draw.rect(self.screen, body_col, lr, border_radius=4)
                pygame.draw.rect(self.screen, rim_col, lr, width=2, border_radius=4)

        # Paredes sólidas fusionadas.
        for rect in phys.solid_rects:
            sr = pygame.Rect(
                int(round(ox + rect.x * s)),
                int(round(oy + rect.y * s)),
                int(round(rect.w * s)) + 1,
                int(round(rect.h * s)) + 1,
            )
            pygame.draw.rect(self.screen, (42, 52, 76), sr, border_radius=4)
            pygame.draw.rect(self.screen, (78, 94, 130), sr, width=1, border_radius=4)

        # Bloques rompibles y gates.
        for (r, c), block in phys.active_blocks.items():
            hp = int(phys.hp_grid[r, c])
            if hp <= 0:
                continue
            br = pygame.Rect(
                int(round(ox + block.x * s)) + 1,
                int(round(oy + block.y * s)) + 1,
                max(6, int(round(block.size * s)) - 2),
                max(6, int(round(block.size * s)) - 2),
            )
            dmg = phys.get_block_damage_ratio(r, c)
            if block.tile_type == "gate":
                base = _mix((74, 152, 255), (30, 74, 160), dmg * 0.45)
                rim = (165, 216, 255)
            elif block.owner_color is not None:
                base = _mix(block.owner_color, (20, 24, 36), 0.28 + dmg * 0.25)
                rim = block.owner_color
            else:
                base = _mix((224, 126, 70), (62, 34, 42), dmg * 0.4)
                rim = (255, 232, 210)
            fl = self.flash_blocks.get((r, c), 0.0)
            if fl > 0.0:
                base = _mix(base, (255, 255, 255), fl * 0.7)
            pygame.draw.rect(self.screen, base, br, border_radius=4)
            if self.shield_blocks.get((r, c), 0.0) > 0.0:
                pygame.draw.rect(self.screen, (240, 248, 255), br, width=3, border_radius=4)
            else:
                pygame.draw.rect(self.screen, rim, br, width=1, border_radius=4)
            t = self.f_tiny.render(str(hp), True, (255, 255, 255))
            self.screen.blit(t, t.get_rect(center=br.center))

        # Estelas.
        for racer in phys.racers:
            pts = self.trails.get(racer.racer_id)
            if not pts or len(pts) < 2:
                continue
            for idx, (wx, wy) in enumerate(pts):
                frac = (idx + 1) / len(pts)
                rad = max(2, int(round(racer.size * s * 0.26 * frac)))
                col = _mix((17, 22, 34), racer.color, frac * 0.65)
                pygame.draw.circle(
                    self.screen, col, (int(round(ox + wx * s)), int(round(oy + wy * s))), rad
                )

        # Corredores.
        for racer in phys.racers:
            px = max(10, int(round(racer.size * s)))
            cx = int(round(ox + racer.x * s))
            cy = int(round(oy + racer.y * s))
            if phys.config.collider_shape == "circle":
                pygame.draw.circle(self.screen, racer.color, (cx, cy), px // 2)
                pygame.draw.circle(self.screen, (18, 22, 34), (cx, cy), px // 2, 2)
            else:
                sq = pygame.Surface((px, px), pygame.SRCALPHA)
                pygame.draw.rect(sq, racer.color, (0, 0, px, px), border_radius=max(3, px // 5))
                pygame.draw.rect(sq, (18, 22, 34), (0, 0, px, px), 2, border_radius=max(3, px // 5))
                rot = pygame.transform.rotate(sq, -math.degrees(racer.angle))
                self.screen.blit(rot, rot.get_rect(center=(cx, cy)))
            num = self.f_tiny.render(str(racer.racer_id + 1), True, (18, 22, 34))
            self.screen.blit(num, num.get_rect(center=(cx, cy)))

        # Partículas.
        for p in self.particles:
            frac = _clamp(p.life / p.max_life, 0.0, 1.0)
            rad = max(1, int(round(p.size * s * frac)))
            pygame.draw.circle(
                self.screen, p.color, (int(round(ox + p.x * s)), int(round(oy + p.y * s))), rad
            )

    def _draw_status_bar(self) -> None:
        bar = pygame.Rect(0, self.win_h - self.STATUS_H, self.win_w, self.STATUS_H)
        pygame.draw.rect(self.screen, (14, 18, 28), bar)
        pygame.draw.line(self.screen, PANEL_BORDER, (0, bar.y), (self.win_w, bar.y), 1)

        if self.status_flash_timer > 0.0 and self.status_flash:
            msg = self.status_flash
            col = TEXT_WARN
        else:
            msg = self.validation_msg
            col = TEXT_OK if self.validation_ok else TEXT_ERR

        self.screen.blit(self.f_small.render(msg, True, col), (14, bar.y + 9))
        hint = "SPACE: Edit/Sim  |  R: Reiniciar  |  P: Pausa  |  G: Seed azar  |  Ctrl+S: Guardar"
        hs = self.f_small.render(hint, True, TEXT_DIM)
        self.screen.blit(hs, hs.get_rect(midright=(self.win_w - 14, bar.centery)))

    def _draw_open_modal(self) -> None:
        overlay = pygame.Surface((self.win_w, self.win_h), pygame.SRCALPHA)
        overlay.fill((6, 9, 16, 175))
        self.screen.blit(overlay, (0, 0))

        mw = 440
        mh = min(560, 110 + max(1, len(self.available_maps)) * 38)
        mx = (self.win_w - mw) // 2
        my = (self.win_h - mh) // 2
        box = pygame.Rect(mx, my, mw, mh)
        pygame.draw.rect(self.screen, PANEL_BG, box, border_radius=12)
        pygame.draw.rect(self.screen, INPUT_ACTIVE, box, width=2, border_radius=12)

        self.screen.blit(
            self.f_title.render(f"Abrir mapa ({self.maps_dir}/)", True, TEXT_MAIN),
            (mx + 20, my + 16),
        )
        y = my + 58
        if not self.available_maps:
            self.screen.blit(
                self.f_small.render("No se encontraron archivos .json.", True, TEXT_DIM),
                (mx + 20, y),
            )
        else:
            for idx, path in enumerate(self.available_maps[:11]):
                self._add_btn(
                    pygame.Rect(mx + 20, y, mw - 40, 32),
                    path.name,
                    f"load_idx:{idx}",
                )
                y += 38

        self._add_btn(
            pygame.Rect(mx + mw - 120, my + mh - 44, 100, 30),
            "CERRAR",
            "close_modal",
            bg=BTN_DANGER,
        )

    def _render(self) -> None:
        self.buttons.clear()
        self.input_rects.clear()
        self.screen.fill(UI_BG)

        if self.mode == "edit":
            self._draw_edit_canvas()
        else:
            self._draw_sim_canvas()

        self._draw_left_panel()
        self._draw_right_panel()
        self._draw_status_bar()

        if self.show_open_modal:
            self._draw_open_modal()

        mouse_pos = pygame.mouse.get_pos()
        for btn in self.buttons:
            self._draw_button(btn, mouse_pos)

        pygame.display.flip()

    def run(self) -> int:
        while self.running:
            dt = self.clock.tick(60) / 1000.0
            self._handle_events()
            self._update(dt)
            self._render()
        pygame.quit()
        return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Visor, editor de mapas y simulador interactivo para square_race."
    )
    parser.add_argument("--map", default=None, help="Mapa JSON inicial opcional.")
    parser.add_argument("--maps-dir", default="maps", help="Carpeta de mapas (def: maps).")
    args = parser.parse_args(argv)
    studio = SquareRaceStudio(initial_map=args.map, maps_dir=args.maps_dir)
    return studio.run()


if __name__ == "__main__":
    raise SystemExit(main())