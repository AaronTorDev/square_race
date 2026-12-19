from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

VALID_TILE_TYPES: frozenset[str] = frozenset(
    {
        "solid",
        "air",
        "breakable",
        "gate",
        "closing_door",
        "oscillating_door",
        "spawn",
        "finish",
    }
)
DESTRUCTIBLE_TYPES: frozenset[str] = frozenset({"breakable", "gate"})
DOOR_TYPES: frozenset[str] = frozenset({"closing_door", "oscillating_door"})
VALID_AXES: frozenset[str] = frozenset({"horizontal", "vertical"})
HORIZONTAL_DIRS: frozenset[str] = frozenset({"center", "left", "right"})
VERTICAL_DIRS: frozenset[str] = frozenset({"center", "top", "bottom"})
VALID_INITIAL_STATES: frozenset[str] = frozenset({"open", "closed"})

OWNER_PALETTE_INDEX: dict[str, int] = {
    "CORAL": 0,
    "CIAN": 1,
    "AMBAR": 2,
    "LIMA": 3,
    "VIOLETA": 4,
    "NARANJA": 5,
    "ROSA": 6,
    "MENTA": 7,
}

OWNER_ALIASES: dict[str, str] = {
    "CORAL": "CORAL",
    "ROJO": "CORAL",
    "RED": "CORAL",
    "CIAN": "CIAN",
    "CYAN": "CIAN",
    "AZUL": "CIAN",
    "BLUE": "CIAN",
    "AMBAR": "AMBAR",
    "AMARILLO": "AMBAR",
    "YELLOW": "AMBAR",
    "LIMA": "LIMA",
    "VERDE": "LIMA",
    "GREEN": "LIMA",
    "VIOLETA": "VIOLETA",
    "MORADO": "VIOLETA",
    "PURPLE": "VIOLETA",
    "NARANJA": "NARANJA",
    "ORANGE": "NARANJA",
    "ROSA": "ROSA",
    "PINK": "ROSA",
    "MENTA": "MENTA",
    "MINT": "MENTA",
}

INDEX_TO_OWNER: dict[int, str] = {idx: name for name, idx in OWNER_PALETTE_INDEX.items()}

OVERRIDE_KEY_RE = re.compile(r"^(0|[1-9]\d*),(0|[1-9]\d*)$")
ALLOWED_BREAKABLE_OVERRIDE_KEYS: frozenset[str] = frozenset({"hits", "owner"})
ALLOWED_GATE_OVERRIDE_KEYS: frozenset[str] = frozenset({"hits"})


class MapValidationError(ValueError):
    """Error lanzado cuando un archivo de mapa no cumple el contrato."""


@dataclass(frozen=True)
class DoorSpec:
    """Definición validada de una puerta progresiva o intermitente."""

    door_id: str
    door_type: str  # "closing_door" | "oscillating_door"
    cells: tuple[tuple[int, int], ...]
    row_min: int
    row_max: int
    col_min: int
    col_max: int
    axis: str       # "horizontal" | "vertical"
    direction: str  # "center" | "left" | "right" | "top" | "bottom"
    start_delay: float
    move_duration: float
    hold_open: float = 0.0
    hold_closed: float = 0.0
    initial_state: str = "open"


@dataclass(frozen=True)
class ValidatedMap:
    """Representación validada e inmutable de un mapa lista para simulación."""

    name: str
    tile_size: int
    width: int
    height: int
    grid: tuple[str, ...]
    legend: dict[str, dict[str, Any]]
    overrides: dict[tuple[int, int], dict[str, Any]]
    tile_types: tuple[tuple[str, ...], ...]
    hp_grid: np.ndarray
    gate_ids: dict[tuple[int, int], str]
    block_owners: dict[tuple[int, int], int]
    block_owner_names: dict[tuple[int, int], str]
    doors: tuple[DoorSpec, ...]
    spawn_points: tuple[tuple[int, int], ...]
    finish_points: tuple[tuple[int, int], ...]
    source_path: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def pixel_width(self) -> int:
        return self.width * self.tile_size

    @property
    def pixel_height(self) -> int:
        return self.height * self.tile_size


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _normalize_owner(raw_owner: Any, context: str) -> tuple[int, str]:
    """Convierte 'VERDE', 'LIMA' o un entero 0..7 en (racer_id, nombre_canonico)."""
    if _is_strict_int(raw_owner):
        if raw_owner not in INDEX_TO_OWNER:
            raise MapValidationError(
                f"Índice 'owner' fuera de rango en {context}: {raw_owner} (permitido 0..7)."
            )
        return int(raw_owner), INDEX_TO_OWNER[int(raw_owner)]

    if isinstance(raw_owner, str) and raw_owner.strip():
        key = raw_owner.strip().upper()
        canonical = OWNER_ALIASES.get(key)
        if canonical is not None:
            return OWNER_PALETTE_INDEX[canonical], canonical
        raise MapValidationError(
            f"Valor 'owner' desconocido {raw_owner!r} en {context}. "
            f"Válidos: {sorted(OWNER_PALETTE_INDEX.keys())} o índices 0..7."
        )

    raise MapValidationError(
        f"'owner' inválido en {context}: se esperaba nombre de color o entero 0..7."
    )


def _validate_top_level(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise MapValidationError("La raíz del JSON debe ser un objeto.")

    for key in ("name", "tile_size", "grid", "legend"):
        if key not in raw:
            raise MapValidationError(f"Falta la clave obligatoria '{key}'.")

    name = raw["name"]
    if not isinstance(name, str) or not name.strip():
        raise MapValidationError("'name' debe ser una cadena no vacía.")

    tile_size = raw["tile_size"]
    if not _is_strict_int(tile_size) or tile_size < 8:
        raise MapValidationError("'tile_size' debe ser un entero >= 8.")

    if "overrides" in raw and not isinstance(raw["overrides"], dict):
        raise MapValidationError("'overrides' debe ser un objeto JSON.")

    return raw


def _validate_door_legend_entry(symbol: str, tile_type: str, spec: dict[str, Any]) -> dict[str, Any]:
    door_id = spec.get("id")
    if not isinstance(door_id, str) or not door_id.strip():
        raise MapValidationError(
            f"La puerta {symbol!r} ({tile_type}) requiere un campo 'id' (str no vacío)."
        )

    axis = spec.get("axis")
    if axis is not None and (not isinstance(axis, str) or axis not in VALID_AXES):
        raise MapValidationError(
            f"La puerta {symbol!r} tiene 'axis' inválido {axis!r}. Permitidos: {sorted(VALID_AXES)}."
        )

    direction = spec.get("direction", "center")
    if not isinstance(direction, str):
        raise MapValidationError(f"La puerta {symbol!r} requiere 'direction' como texto.")
    if axis == "horizontal" and direction not in HORIZONTAL_DIRS:
        raise MapValidationError(
            f"Dirección {direction!r} inválida para axis='horizontal' en puerta {symbol!r}."
        )
    if axis == "vertical" and direction not in VERTICAL_DIRS:
        raise MapValidationError(
            f"Dirección {direction!r} inválida para axis='vertical' en puerta {symbol!r}."
        )
    if axis is None and direction not in (HORIZONTAL_DIRS | VERTICAL_DIRS):
        raise MapValidationError(
            f"Dirección {direction!r} inválida en puerta {symbol!r}."
        )

    start_delay = spec.get("start_delay", 0.0)
    if not _is_strict_number(start_delay) or float(start_delay) < 0.0:
        raise MapValidationError(
            f"La puerta {symbol!r} requiere 'start_delay' numérico >= 0."
        )

    entry: dict[str, Any] = {
        "type": tile_type,
        "id": door_id.strip(),
        "axis": axis,
        "direction": direction,
        "start_delay": float(start_delay),
    }

    if tile_type == "closing_door":
        close_dur = spec.get("close_duration", spec.get("move_duration", 3.0))
        if not _is_strict_number(close_dur) or float(close_dur) <= 0.0:
            raise MapValidationError(
                f"La puerta closing_door {symbol!r} requiere 'close_duration' > 0."
            )
        entry["move_duration"] = float(close_dur)
        entry["hold_open"] = 0.0
        entry["hold_closed"] = 0.0
        entry["initial_state"] = "open"
    else:
        move_dur = spec.get("move_duration", 1.5)
        hold_open = spec.get("hold_open", 1.2)
        hold_closed = spec.get("hold_closed", 1.2)
        initial_state = spec.get("initial_state", "open")

        if not _is_strict_number(move_dur) or float(move_dur) <= 0.0:
            raise MapValidationError(
                f"La puerta oscillating_door {symbol!r} requiere 'move_duration' > 0."
            )
        if not _is_strict_number(hold_open) or float(hold_open) < 0.0:
            raise MapValidationError(
                f"La puerta oscillating_door {symbol!r} requiere 'hold_open' >= 0."
            )
        if not _is_strict_number(hold_closed) or float(hold_closed) < 0.0:
            raise MapValidationError(
                f"La puerta oscillating_door {symbol!r} requiere 'hold_closed' >= 0."
            )
        if not isinstance(initial_state, str) or initial_state not in VALID_INITIAL_STATES:
            raise MapValidationError(
                f"La puerta oscillating_door {symbol!r} requiere 'initial_state' en {sorted(VALID_INITIAL_STATES)}."
            )
        entry["move_duration"] = float(move_dur)
        entry["hold_open"] = float(hold_open)
        entry["hold_closed"] = float(hold_closed)
        entry["initial_state"] = initial_state

    return entry


def _validate_legend(legend: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(legend, dict) or not legend:
        raise MapValidationError("'legend' debe ser un objeto no vacío.")

    normalized: dict[str, dict[str, Any]] = {}
    for symbol, spec in legend.items():
        if not isinstance(symbol, str) or len(symbol) != 1 or not symbol.isascii():
            raise MapValidationError(
                f"Clave de leyenda inválida {symbol!r}: debe ser un único carácter ASCII."
            )
        if not isinstance(spec, dict):
            raise MapValidationError(
                f"La definición de {symbol!r} en 'legend' debe ser un objeto."
            )

        tile_type = spec.get("type")
        if not isinstance(tile_type, str) or tile_type not in VALID_TILE_TYPES:
            raise MapValidationError(
                f"Tipo inválido {tile_type!r} para el símbolo {symbol!r}. "
                f"Permitidos: {sorted(VALID_TILE_TYPES)}."
            )

        if tile_type in DOOR_TYPES:
            normalized[symbol] = _validate_door_legend_entry(symbol, tile_type, spec)
            continue

        entry: dict[str, Any] = {"type": tile_type}

        if tile_type == "breakable":
            hits = spec.get("hits")
            if not _is_strict_int(hits) or hits < 1:
                raise MapValidationError(
                    f"El bloque breakable {symbol!r} requiere 'hits' entero >= 1."
                )
            entry["hits"] = hits
            if "owner" in spec and spec["owner"] is not None:
                owner_id, owner_name = _normalize_owner(
                    spec["owner"], f"legend[{symbol!r}]"
                )
                entry["owner_id"] = owner_id
                entry["owner"] = owner_name
        elif tile_type == "gate":
            gate_id = spec.get("id")
            if not isinstance(gate_id, str) or not gate_id.strip():
                raise MapValidationError(
                    f"La compuerta {symbol!r} requiere un campo 'id' (str no vacío)."
                )
            hits = spec.get("hits")
            if not _is_strict_int(hits) or hits < 1:
                raise MapValidationError(
                    f"La compuerta {symbol!r} requiere 'hits' entero >= 1."
                )
            entry["id"] = gate_id.strip()
            entry["hits"] = hits

        normalized[symbol] = entry

    return normalized


def _validate_grid(
    grid: Any, legend: dict[str, dict[str, Any]]
) -> tuple[tuple[str, ...], int, int]:
    if not isinstance(grid, list) or len(grid) < 3:
        raise MapValidationError("'grid' debe ser una lista de al menos 3 filas.")

    expected_width: int | None = None
    rows: list[str] = []

    for r_idx, row in enumerate(grid):
        if not isinstance(row, str) or len(row) < 3:
            raise MapValidationError(
                f"La fila {r_idx} debe ser una cadena de al menos 3 caracteres."
            )
        if not row.isascii():
            raise MapValidationError(
                f"La fila {r_idx} contiene caracteres no ASCII."
            )
        if expected_width is None:
            expected_width = len(row)
        elif len(row) != expected_width:
            raise MapValidationError(
                f"Ancho inconsistente en la fila {r_idx}: "
                f"esperado {expected_width}, encontrado {len(row)}."
            )

        for c_idx, ch in enumerate(row):
            if ch not in legend:
                raise MapValidationError(
                    f"Símbolo no definido {ch!r} en ({r_idx},{c_idx})."
                )
        rows.append(row)

    assert expected_width is not None
    height = len(rows)
    width = expected_width

    for c_idx in range(width):
        if legend[rows[0][c_idx]]["type"] != "solid":
            raise MapValidationError(
                f"Borde superior abierto en (0,{c_idx}): '{rows[0][c_idx]}' no es 'solid'."
            )
        if legend[rows[height - 1][c_idx]]["type"] != "solid":
            raise MapValidationError(
                f"Borde inferior abierto en ({height - 1},{c_idx}): "
                f"'{rows[height - 1][c_idx]}' no es 'solid'."
            )

    for r_idx in range(height):
        if legend[rows[r_idx][0]]["type"] != "solid":
            raise MapValidationError(
                f"Borde izquierdo abierto en ({r_idx},0): '{rows[r_idx][0]}' no es 'solid'."
            )
        if legend[rows[r_idx][width - 1]]["type"] != "solid":
            raise MapValidationError(
                f"Borde derecho abierto en ({r_idx},{width - 1}): "
                f"'{rows[r_idx][width - 1]}' no es 'solid'."
            )

    return tuple(rows), width, height


def _validate_overrides(
    raw_overrides: dict[str, Any],
    tile_types: tuple[tuple[str, ...], ...],
    width: int,
    height: int,
) -> dict[tuple[int, int], dict[str, Any]]:
    parsed: dict[tuple[int, int], dict[str, Any]] = {}

    for key, spec in raw_overrides.items():
        if not isinstance(key, str) or not OVERRIDE_KEY_RE.match(key):
            raise MapValidationError(
                f"Clave de override inválida {key!r}: usa formato 'fila,col' sin espacios ni ceros a la izquierda."
            )

        r_str, c_str = key.split(",", 1)
        row, col = int(r_str), int(c_str)

        if not (0 <= row < height and 0 <= col < width):
            raise MapValidationError(
                f"Override fuera de rango en '{key}' (mapa {height}x{width})."
            )

        t_type = tile_types[row][col]
        if t_type not in DESTRUCTIBLE_TYPES:
            raise MapValidationError(
                f"Override inválido en '{key}': la celda es de tipo '{t_type}' "
                f"(solo permitido en {sorted(DESTRUCTIBLE_TYPES)})."
            )

        if not isinstance(spec, dict) or not spec:
            raise MapValidationError(
                f"El valor de override en '{key}' debe ser un objeto no vacío."
            )

        allowed = (
            ALLOWED_BREAKABLE_OVERRIDE_KEYS
            if t_type == "breakable"
            else ALLOWED_GATE_OVERRIDE_KEYS
        )
        unknown = set(spec.keys()) - allowed
        if unknown:
            raise MapValidationError(
                f"Claves no soportadas en override '{key}' ({t_type}): {sorted(unknown)}."
            )

        entry: dict[str, Any] = {}
        if "hits" in spec:
            hits = spec["hits"]
            if not _is_strict_int(hits) or hits < 1:
                raise MapValidationError(
                    f"El override en '{key}' requiere 'hits' entero >= 1."
                )
            entry["hits"] = hits

        if "owner" in spec:
            if spec["owner"] is None:
                entry["owner"] = None
                entry["owner_id"] = None
            else:
                owner_id, owner_name = _normalize_owner(
                    spec["owner"], f"overrides[{key!r}]"
                )
                entry["owner"] = owner_name
                entry["owner_id"] = owner_id

        parsed[(row, col)] = entry

    return parsed


def _build_doors(
    door_cells: dict[str, list[tuple[int, int]]],
    door_meta: dict[str, dict[str, Any]],
) -> tuple[DoorSpec, ...]:
    specs: list[DoorSpec] = []
    for door_id in sorted(door_cells.keys()):
        cells = tuple(sorted(door_cells[door_id]))
        meta = door_meta[door_id]
        r_min = min(r for r, _ in cells)
        r_max = max(r for r, _ in cells)
        c_min = min(c for _, c in cells)
        c_max = max(c for _, c in cells)

        axis = meta["axis"]
        if axis is None:
            axis = "horizontal" if (c_max - c_min) >= (r_max - r_min) else "vertical"

        direction = meta["direction"]
        if axis == "horizontal" and direction not in HORIZONTAL_DIRS:
            raise MapValidationError(
                f"La puerta '{door_id}' con axis='horizontal' no admite direction={direction!r}."
            )
        if axis == "vertical" and direction not in VERTICAL_DIRS:
            raise MapValidationError(
                f"La puerta '{door_id}' con axis='vertical' no admite direction={direction!r}."
            )

        specs.append(
            DoorSpec(
                door_id=door_id,
                door_type=meta["type"],
                cells=cells,
                row_min=r_min,
                row_max=r_max,
                col_min=c_min,
                col_max=c_max,
                axis=axis,
                direction=direction,
                start_delay=meta["start_delay"],
                move_duration=meta["move_duration"],
                hold_open=meta["hold_open"],
                hold_closed=meta["hold_closed"],
                initial_state=meta["initial_state"],
            )
        )
    return tuple(specs)


def _bfs_reachable(
    start: tuple[int, int],
    tile_types: tuple[tuple[str, ...], ...],
    width: int,
    height: int,
    blocked_types: frozenset[str],
) -> set[tuple[int, int]]:
    visited: set[tuple[int, int]] = {start}
    queue: deque[tuple[int, int]] = deque([start])

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                coord = (nr, nc)
                if coord not in visited and tile_types[nr][nc] not in blocked_types:
                    visited.add(coord)
                    queue.append(coord)

    return visited


def _validate_connectivity(
    tile_types: tuple[tuple[str, ...], ...],
    spawn_points: tuple[tuple[int, int], ...],
    finish_points: tuple[tuple[int, int], ...],
    width: int,
    height: int,
) -> list[str]:
    warnings: list[str] = []
    finish_set = set(finish_points)

    solid_only = frozenset({"solid"})
    for sp in spawn_points:
        reachable = _bfs_reachable(sp, tile_types, width, height, solid_only)
        if not (reachable & finish_set):
            raise MapValidationError(
                f"El punto de spawn {sp} no tiene camino hacia ninguna meta 'finish' "
                f"(ni siquiera destruyendo bloques)."
            )

    solid_and_destructible = frozenset({"solid", "breakable", "gate"})
    has_open_route = any(
        _bfs_reachable(sp, tile_types, width, height, solid_and_destructible) & finish_set
        for sp in spawn_points
    )
    if not has_open_route:
        warnings.append(
            "No existe ruta libre sin destruir bloques: el mapa requiere romper al menos una celda 'breakable' o 'gate'."
        )

    return warnings


def validate_map_dict(
    raw: Any, source_path: str | None = None
) -> ValidatedMap:
    data = _validate_top_level(raw)
    legend = _validate_legend(data["legend"])
    grid, width, height = _validate_grid(data["grid"], legend)

    tile_types_list: list[tuple[str, ...]] = []
    hp_grid = np.zeros((height, width), dtype=np.int32)
    gate_ids: dict[tuple[int, int], str] = {}
    block_owners: dict[tuple[int, int], int] = {}
    block_owner_names: dict[tuple[int, int], str] = {}
    door_cells: dict[str, list[tuple[int, int]]] = {}
    door_meta: dict[str, dict[str, Any]] = {}
    spawns: list[tuple[int, int]] = []
    finishes: list[tuple[int, int]] = []

    for r_idx, row in enumerate(grid):
        row_types: list[str] = []
        for c_idx, ch in enumerate(row):
            spec = legend[ch]
            t_type = spec["type"]
            row_types.append(t_type)

            if t_type == "breakable":
                hp_grid[r_idx, c_idx] = spec["hits"]
                if "owner_id" in spec:
                    block_owners[(r_idx, c_idx)] = spec["owner_id"]
                    block_owner_names[(r_idx, c_idx)] = spec["owner"]
            elif t_type == "gate":
                hp_grid[r_idx, c_idx] = spec["hits"]
                gate_ids[(r_idx, c_idx)] = spec["id"]
            elif t_type in DOOR_TYPES:
                d_id = spec["id"]
                if d_id in door_meta and door_meta[d_id] != spec:
                    raise MapValidationError(
                        f"La puerta '{d_id}' tiene definiciones incompatibles en la leyenda."
                    )
                door_meta[d_id] = spec
                door_cells.setdefault(d_id, []).append((r_idx, c_idx))
            elif t_type == "spawn":
                spawns.append((r_idx, c_idx))
            elif t_type == "finish":
                finishes.append((r_idx, c_idx))
        tile_types_list.append(tuple(row_types))

    if not spawns:
        raise MapValidationError("El mapa debe contener al menos una celda 'spawn'.")
    if not finishes:
        raise MapValidationError("El mapa debe contener al menos una celda 'finish'.")

    tile_types = tuple(tile_types_list)
    overrides = _validate_overrides(
        data.get("overrides", {}), tile_types, width, height
    )

    for (r_idx, c_idx), ov in overrides.items():
        if "hits" in ov:
            hp_grid[r_idx, c_idx] = ov["hits"]
        if "owner_id" in ov:
            if ov["owner_id"] is None:
                block_owners.pop((r_idx, c_idx), None)
                block_owner_names.pop((r_idx, c_idx), None)
            else:
                block_owners[(r_idx, c_idx)] = ov["owner_id"]
                block_owner_names[(r_idx, c_idx)] = ov["owner"]

    doors = _build_doors(door_cells, door_meta)
    warnings = _validate_connectivity(
        tile_types, tuple(spawns), tuple(finishes), width, height
    )

    return ValidatedMap(
        name=data["name"].strip(),
        tile_size=data["tile_size"],
        width=width,
        height=height,
        grid=grid,
        legend=legend,
        overrides=overrides,
        tile_types=tile_types,
        hp_grid=hp_grid,
        gate_ids=gate_ids,
        block_owners=block_owners,
        block_owner_names=block_owner_names,
        doors=doors,
        spawn_points=tuple(spawns),
        finish_points=tuple(finishes),
        source_path=source_path,
        warnings=tuple(warnings),
    )


def load_and_validate_map(map_path: str | Path) -> ValidatedMap:
    path = Path(map_path)
    if not path.is_file():
        raise MapValidationError(f"No se encontró el archivo de mapa: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MapValidationError(
            f"JSON malformado en {path} (línea {exc.lineno}, columna {exc.colno}): {exc.msg}"
        ) from exc

    return validate_map_dict(raw, source_path=str(path))


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valida un mapa JSON matricial de square_race."
    )
    parser.add_argument("map_path", help="Ruta al archivo JSON del mapa.")
    args = parser.parse_args(argv)

    try:
        vmap = load_and_validate_map(args.map_path)
    except MapValidationError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    breakable_count = sum(
        1
        for r in range(vmap.height)
        for c in range(vmap.width)
        if vmap.tile_types[r][c] == "breakable"
    )
    print(
        f"[OK] Mapa '{vmap.name}' válido | {vmap.width}x{vmap.height} tiles "
        f"({vmap.pixel_width}x{vmap.pixel_height} px, tile_size={vmap.tile_size})"
    )
    print(
        f"     Spawns: {len(vmap.spawn_points)} | Finishes: {len(vmap.finish_points)} | "
        f"Breakables: {breakable_count} (por color: {len(vmap.block_owners)}) | "
        f"Gates: {len(vmap.gate_ids)} celdas | Puertas dinámicas: {len(vmap.doors)} | "
        f"Overrides: {len(vmap.overrides)}"
    )
    for d in vmap.doors:
        print(
            f"     [DOOR] {d.door_id} ({d.door_type}, {d.axis}/{d.direction}) "
            f"delay={d.start_delay}s move={d.move_duration}s"
        )
    for w in vmap.warnings:
        print(f"     [INFO] {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())