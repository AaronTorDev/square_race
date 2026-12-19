from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
from typing import Literal, Sequence

from engine.audio import AudioFallbackMode, DynamicAudioMixer, mux_video_and_audio

import pygame

from engine.physics import (
    DEFAULT_SUBSTEPS_PER_FRAME,
    PhysicsConfig,
    PhysicsEvent,
    RacePhysics,
    RaceSummary,
)
from engine.validator import ValidatedMap

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


@dataclass(frozen=True)
class RenderConfig:
    """Configuración visual y de codificación de video vertical."""

    width: int = 1080
    height: int = 1920
    fps: int = 60
    substeps_per_frame: int = DEFAULT_SUBSTEPS_PER_FRAME
    side_padding: int = 56
    top_margin: int = 230
    bottom_margin: int = 90
    fit_mode: Literal["auto", "scroll", "fit"] = "auto"
    camera_lead_ratio: float = 0.42
    camera_smooth: float = 0.14
    trail_length: int = 18
    hitstop_break_frames: int = 2
    hitstop_gate_frames: int = 3
    hitstop_cooldown_frames: int = 10
    crf: int = 18
    preset: str = "medium"
    ffmpeg_bin: str = "ffmpeg"
    audio_enabled: bool = True
    audio_config_path: str | None = "assets/audio/audio_config.json"
    audio_fallback: AudioFallbackMode = "synth"
    master_volume: float | None = None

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
    angle: float = 0.0
    ang_vel: float = 0.0
    gravity: float = 520.0
    is_shard: bool = False


@dataclass
class _RingWave:
    x: float
    y: float
    radius: float
    max_radius: float
    life: float
    max_life: float
    color: tuple[int, int, int]
    width: int = 6


@dataclass
class _FloatingBanner:
    text: str
    color: tuple[int, int, int]
    life: float
    max_life: float


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _mix_color(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = _clamp(t, 0.0, 1.0)
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def _load_font(size: int, bold: bool = False) -> pygame.font.Font:
    candidates = ("dejavusans", "liberation sans", "arial", "helvetica")
    for name in candidates:
        try:
            path = pygame.font.match_font(name, bold=bold)
            if path:
                return pygame.font.Font(path, size)
        except Exception:
            continue
    font = pygame.font.Font(None, size)
    font.set_bold(bold)
    return font


class FFmpegPipeWriter:
    """Envía frames RGB24 directamente a ffmpeg por stdin para generar H.264 yuv420p."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: int,
        crf: int = 18,
        preset: str = "medium",
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        resolved = shutil.which(ffmpeg_bin)
        if resolved is None:
            raise RuntimeError(
                f"No se encontró '{ffmpeg_bin}' en el PATH del sistema. "
                "Instala ffmpeg para exportar archivos .mp4."
            )

        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.frames_written = 0
        self._closed = False

        cmd = [
            resolved,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write_surface(self, surface: pygame.Surface) -> None:
        if self._closed:
            raise RuntimeError("FFmpegPipeWriter ya está cerrado.")
        if surface.get_size() != (self.width, self.height):
            raise ValueError(
                f"Tamaño de frame inválido: {surface.get_size()} != {(self.width, self.height)}"
            )
        if self._proc.stdin is None:
            raise RuntimeError("stdin de ffmpeg no está disponible.")

        raw = pygame.image.tobytes(surface, "RGB")
        try:
            self._proc.stdin.write(raw)
        except BrokenPipeError as exc:
            err_msg = self._read_stderr()
            raise RuntimeError(
                f"ffmpeg cerró la tubería prematuramente: {err_msg or exc}"
            ) from exc
        self.frames_written += 1

    def _read_stderr(self) -> str:
        if self._proc.stderr is None:
            return ""
        try:
            return self._proc.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def close(self, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True

        if abort:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except Exception:
                pass
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._read_stderr()
            if self.output_path.exists():
                try:
                    self.output_path.unlink()
                except OSError:
                    pass
            return

        if self._proc.stdin is not None:
            try:
                self._proc.stdin.flush()
                self._proc.stdin.close()
            except Exception:
                pass

        stderr_output = self._read_stderr()
        return_code = self._proc.wait()
        if return_code != 0:
            raise RuntimeError(
                f"ffmpeg terminó con código {return_code}: {stderr_output}"
            )

    def __enter__(self) -> FFmpegPipeWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(abort=(exc_type is not None))


class RaceRenderer:
    """Renderizador offscreen 1080x1920 con bloques por color, puertas dinámicas y cámara auto."""

    BG_TOP = (12, 16, 26)
    BG_BOTTOM = (22, 27, 42)
    ARENA_BG = (17, 22, 34)
    ARENA_GRID = (28, 36, 54)

    WALL_FILL = (40, 49, 72)
    WALL_TOP = (64, 77, 108)
    WALL_SHADOW = (7, 9, 16)
    WALL_BORDER = (80, 96, 132)

    BREAKABLE_LOW = (226, 128, 72)
    BREAKABLE_HIGH = (172, 66, 86)
    GATE_COLOR = (74, 152, 255)
    GATE_ACCENT = (160, 212, 255)

    CLOSE_DOOR_COLOR = (220, 70, 90)
    CLOSE_DOOR_RIM = (255, 166, 178)
    OSC_DOOR_COLOR = (130, 102, 255)
    OSC_DOOR_RIM = (206, 194, 255)

    FINISH_A = (46, 214, 134)
    FINISH_B = (24, 38, 38)

    TEXT_PRIMARY = (242, 246, 255)
    TEXT_MUTED = (152, 166, 194)

    def __init__(
        self,
        physics: RacePhysics,
        config: RenderConfig | None = None,
    ) -> None:
        self.physics = physics
        self.vmap: ValidatedMap = physics.vmap
        self.cfg = config if config is not None else RenderConfig()
        self.rng = random.Random(physics.seed ^ 0x5F3759DF)

        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        self.surface = pygame.Surface((self.cfg.width, self.cfg.height))
        self.bg_surface = self._build_background_surface()

        usable_w = self.cfg.width - self.cfg.side_padding * 2
        usable_h = self.cfg.height - self.cfg.top_margin - self.cfg.bottom_margin
        scale_w = usable_w / float(self.vmap.pixel_width)
        scale_h = usable_h / float(self.vmap.pixel_height)

        if self.cfg.fit_mode == "fit":
            self.scale = min(scale_w, scale_h)
            self.static_camera = True
        elif self.cfg.fit_mode == "scroll":
            self.scale = scale_w
            self.static_camera = False
        else:
            # Modo auto: si el mapa cabe completo en la ventana vertical, cámara fija.
            if scale_h >= scale_w:
                self.scale = scale_w
                self.static_camera = True
            else:
                self.scale = scale_w
                self.static_camera = False

        self.offset_x = (self.cfg.width - self.vmap.pixel_width * self.scale) * 0.5
        if self.static_camera:
            rendered_h = self.vmap.pixel_height * self.scale
            centered_top = self.cfg.top_margin + (usable_h - rendered_h) * 0.5
            self._static_cam_y = -centered_top / self.scale
        else:
            self._static_cam_y = 0.0

        self.font_title = _load_font(34, bold=True)
        self.font_timer = _load_font(42, bold=True)
        self.font_hud = _load_font(24, bold=True)
        self.font_small = _load_font(20, bold=False)
        self.font_banner = _load_font(44, bold=True)
        self.font_podium_title = _load_font(48, bold=True)
        self.font_podium_row = _load_font(32, bold=True)
        hp_font_px = max(16, int(round(self.vmap.tile_size * self.scale * 0.42)))
        self.font_block_hp = _load_font(hp_font_px, bold=True)

        self.cam_y = self._target_camera_y()
        self.shake_mag = 0.0
        self.hitstop_remaining = 0
        self.hitstop_cooldown = 0
        self.trails: dict[int, deque[tuple[float, float]]] = {
            r.racer_id: deque(maxlen=self.cfg.trail_length) for r in physics.racers
        }
        self.block_flash: dict[tuple[int, int], float] = {}
        self.block_shield_flash: dict[tuple[int, int], float] = {}
        self.particles: list[_Particle] = []
        self.waves: list[_RingWave] = []
        self.banner: _FloatingBanner | None = None

        self._crack_cache: dict[tuple[int, int], list[list[tuple[float, float]]]] = {}
        self._precompute_cracks()

        self._racer_sprites: dict[int, pygame.Surface] = {}
        self._precompute_racer_sprites()

        self.shadow_layer = pygame.Surface(
            (self.cfg.width, self.cfg.height), pygame.SRCALPHA
        )

    def _build_background_surface(self) -> pygame.Surface:
        surf = pygame.Surface((self.cfg.width, self.cfg.height))
        h = self.cfg.height
        for y in range(0, h, 4):
            t = y / max(1, h - 1)
            col = _mix_color(self.BG_TOP, self.BG_BOTTOM, t)
            pygame.draw.rect(surf, col, (0, y, self.cfg.width, 4))
        return surf

    def _precompute_cracks(self) -> None:
        for (r, c), block in self.physics.active_blocks.items():
            crng = random.Random(r * 10007 + c * 1009 + block.max_hp * 37)
            strokes: list[list[tuple[float, float]]] = []
            for _ in range(6):
                edge = crng.randrange(4)
                if edge == 0:
                    sx, sy = crng.uniform(0.18, 0.82), 0.04
                    ang = crng.uniform(0.35 * math.pi, 0.65 * math.pi)
                elif edge == 1:
                    sx, sy = 0.96, crng.uniform(0.18, 0.82)
                    ang = crng.uniform(0.85 * math.pi, 1.15 * math.pi)
                elif edge == 2:
                    sx, sy = crng.uniform(0.18, 0.82), 0.96
                    ang = crng.uniform(1.35 * math.pi, 1.65 * math.pi)
                else:
                    sx, sy = 0.04, crng.uniform(0.18, 0.82)
                    ang = crng.uniform(-0.15 * math.pi, 0.15 * math.pi)

                pts = [(sx, sy)]
                cx, cy = sx, sy
                for _seg in range(crng.randint(3, 4)):
                    step_len = crng.uniform(0.16, 0.24)
                    ang += crng.uniform(-0.55, 0.55)
                    cx = _clamp(cx + math.cos(ang) * step_len, 0.05, 0.95)
                    cy = _clamp(cy + math.sin(ang) * step_len, 0.05, 0.95)
                    pts.append((cx, cy))
                strokes.append(pts)
            self._crack_cache[(r, c)] = strokes

    def _precompute_racer_sprites(self) -> None:
        for racer in self.physics.racers:
            px = max(12, int(round(racer.size * self.scale)))
            surf = pygame.Surface((px, px), pygame.SRCALPHA)
            radius = max(4, int(round(px * 0.22)))

            dark_outline = _mix_color(racer.color, (10, 12, 20), 0.55)
            light_gloss = _mix_color(racer.color, (255, 255, 255), 0.42)

            pygame.draw.rect(surf, racer.color, (0, 0, px, px), border_radius=radius)
            gloss_rect = pygame.Rect(
                int(px * 0.14),
                int(px * 0.12),
                max(2, int(px * 0.72)),
                max(2, int(px * 0.26)),
            )
            pygame.draw.rect(
                surf,
                (*light_gloss, 145),
                gloss_rect,
                border_radius=max(2, radius // 2),
            )
            pygame.draw.rect(
                surf,
                dark_outline,
                (0, 0, px, px),
                width=max(2, px // 13),
                border_radius=radius,
            )

            label = str(racer.racer_id + 1)
            font = _load_font(max(14, int(px * 0.52)), bold=True)
            txt = font.render(label, True, (18, 22, 32))
            surf.blit(txt, txt.get_rect(center=(px // 2, px // 2 + 1)))
            self._racer_sprites[racer.racer_id] = surf

    def _target_camera_y(self) -> float:
        if self.static_camera:
            return self._static_cam_y
        focus_world_y = self.physics.get_pack_center_y()
        desired_cam_y = focus_world_y - (
            self.cfg.height * self.cfg.camera_lead_ratio
        ) / self.scale
        view_world_h = self.cfg.height / self.scale
        top_pad = self.cfg.top_margin / self.scale
        bot_pad = self.cfg.bottom_margin / self.scale
        min_cam = -top_pad
        max_cam = max(min_cam, self.vmap.pixel_height - view_world_h + bot_pad)
        return _clamp(desired_cam_y, min_cam, max_cam)

    def _world_to_screen(self, wx: float, wy: float) -> tuple[float, float]:
        sx = self.offset_x + wx * self.scale
        sy = (wy - self.cam_y) * self.scale
        return sx, sy

    def process_events(self, events: Sequence[PhysicsEvent]) -> None:
        for ev in events:
            if ev.kind == "block_blocked":
                if ev.row is not None and ev.col is not None:
                    self.block_shield_flash[(ev.row, ev.col)] = 1.0
                self._spawn_sparks(ev.x, ev.y, (215, 228, 255), count=4, speed_scale=0.6)

            elif ev.kind == "block_hit":
                if ev.row is not None and ev.col is not None:
                    self.block_flash[(ev.row, ev.col)] = 1.0
                self._spawn_sparks(ev.x, ev.y, ev.color, count=6, speed_scale=0.8)
                self.shake_mag = max(self.shake_mag, 2.8)

            elif ev.kind == "block_break":
                if ev.row is not None and ev.col is not None:
                    self.block_flash.pop((ev.row, ev.col), None)
                    self.block_shield_flash.pop((ev.row, ev.col), None)
                block_col = ev.color if ev.owner_id is not None else (
                    self.GATE_COLOR
                    if ev.tile_type == "gate"
                    else _mix_color(self.BREAKABLE_LOW, self.BREAKABLE_HIGH, 0.5)
                )
                self._spawn_shards(ev.x, ev.y, block_col, count=12)
                self._spawn_sparks(ev.x, ev.y, ev.color, count=8, speed_scale=1.2)
                self.waves.append(
                    _RingWave(
                        x=ev.x,
                        y=ev.y,
                        radius=10.0,
                        max_radius=float(self.vmap.tile_size) * 1.45,
                        life=0.28,
                        max_life=0.28,
                        color=_mix_color(block_col, (255, 255, 255), 0.35),
                        width=5,
                    )
                )
                self.shake_mag = max(self.shake_mag, 7.5)
                if self.hitstop_cooldown <= 0:
                    self.hitstop_remaining = max(
                        self.hitstop_remaining, self.cfg.hitstop_break_frames
                    )
                    self.hitstop_cooldown = self.cfg.hitstop_cooldown_frames

            elif ev.kind == "gate_open":
                gate_label = (ev.gate_id or "GATE").replace("_", " ").upper()
                self.banner = _FloatingBanner(
                    text=f"{gate_label} ABIERTA",
                    color=self.GATE_ACCENT,
                    life=1.2,
                    max_life=1.2,
                )
                self.waves.append(
                    _RingWave(
                        x=ev.x,
                        y=ev.y,
                        radius=16.0,
                        max_radius=float(self.vmap.tile_size) * 3.6,
                        life=0.42,
                        max_life=0.42,
                        color=self.GATE_ACCENT,
                        width=7,
                    )
                )
                self.shake_mag = max(self.shake_mag, 12.0)
                if self.hitstop_cooldown <= 0:
                    self.hitstop_remaining = max(
                        self.hitstop_remaining, self.cfg.hitstop_gate_frames
                    )
                    self.hitstop_cooldown = self.cfg.hitstop_cooldown_frames

            elif ev.kind == "racer_finish":
                racer = self.physics.racers[ev.racer_id]
                self._spawn_confetti(ev.x, ev.y, racer.color, count=26)
                if ev.rank == 1:
                    self.banner = _FloatingBanner(
                        text=f"GANADOR: {racer.name}",
                        color=racer.color,
                        life=2.4,
                        max_life=2.4,
                    )
                    self.shake_mag = max(self.shake_mag, 9.0)

    def _spawn_sparks(
        self,
        wx: float,
        wy: float,
        color: tuple[int, int, int],
        count: int,
        speed_scale: float = 1.0,
    ) -> None:
        for _ in range(count):
            ang = self.rng.uniform(0.0, math.tau)
            spd = self.rng.uniform(90.0, 290.0) * speed_scale
            max_life = self.rng.uniform(0.18, 0.34)
            self.particles.append(
                _Particle(
                    x=wx,
                    y=wy,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    size=self.rng.uniform(3.0, 6.5),
                    life=max_life,
                    max_life=max_life,
                    color=_mix_color(color, (255, 255, 255), self.rng.uniform(0.15, 0.55)),
                    gravity=360.0,
                )
            )

    def _spawn_shards(
        self, wx: float, wy: float, color: tuple[int, int, int], count: int
    ) -> None:
        ts = float(self.vmap.tile_size)
        for _ in range(count):
            ang = self.rng.uniform(0.0, math.tau)
            spd = self.rng.uniform(120.0, 420.0)
            max_life = self.rng.uniform(0.35, 0.65)
            self.particles.append(
                _Particle(
                    x=wx + self.rng.uniform(-ts * 0.25, ts * 0.25),
                    y=wy + self.rng.uniform(-ts * 0.25, ts * 0.25),
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 90.0,
                    size=self.rng.uniform(7.0, 14.0),
                    life=max_life,
                    max_life=max_life,
                    color=_mix_color(color, (255, 240, 220), self.rng.uniform(0.0, 0.25)),
                    angle=self.rng.uniform(0.0, 360.0),
                    ang_vel=self.rng.uniform(-420.0, 420.0),
                    gravity=760.0,
                    is_shard=True,
                )
            )

    def _spawn_confetti(
        self, wx: float, wy: float, color: tuple[int, int, int], count: int
    ) -> None:
        for _ in range(count):
            ang = self.rng.uniform(-math.pi, 0.0)
            spd = self.rng.uniform(160.0, 480.0)
            max_life = self.rng.uniform(0.65, 1.3)
            mix_col = _mix_color(
                color,
                (255, 255, 255) if self.rng.random() < 0.4 else (255, 228, 92),
                self.rng.uniform(0.0, 0.55),
            )
            self.particles.append(
                _Particle(
                    x=wx,
                    y=wy,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd - 60.0,
                    size=self.rng.uniform(6.0, 11.0),
                    life=max_life,
                    max_life=max_life,
                    color=mix_col,
                    angle=self.rng.uniform(0.0, 360.0),
                    ang_vel=self.rng.uniform(-360.0, 360.0),
                    gravity=420.0,
                    is_shard=True,
                )
            )

    def update_visuals(self, dt: float) -> None:
        if self.hitstop_cooldown > 0:
            self.hitstop_cooldown -= 1

        if self.static_camera:
            self.cam_y = self._static_cam_y
        else:
            target = self._target_camera_y()
            self.cam_y += (target - self.cam_y) * self.cfg.camera_smooth

        self.shake_mag *= 0.80
        if self.shake_mag < 0.25:
            self.shake_mag = 0.0

        for d in (self.block_flash, self.block_shield_flash):
            expired = []
            for coord, strength in d.items():
                nxt = strength - dt * 8.0
                if nxt <= 0.0:
                    expired.append(coord)
                else:
                    d[coord] = nxt
            for coord in expired:
                d.pop(coord, None)

        for racer in self.physics.racers:
            self.trails[racer.racer_id].append((racer.x, racer.y))

        alive_particles: list[_Particle] = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0.0:
                continue
            p.vy += p.gravity * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.angle += p.ang_vel * dt
            alive_particles.append(p)
        self.particles = alive_particles

        alive_waves: list[_RingWave] = []
        for w in self.waves:
            w.life -= dt
            if w.life <= 0.0:
                continue
            progress = 1.0 - (w.life / w.max_life)
            w.radius = 10.0 + (w.max_radius - 10.0) * (1.0 - (1.0 - progress) ** 2)
            alive_waves.append(w)
        self.waves = alive_waves

        if self.banner is not None:
            self.banner.life -= dt
            if self.banner.life <= 0.0:
                self.banner = None

    def consume_hitstop(self) -> bool:
        if self.hitstop_remaining > 0:
            self.hitstop_remaining -= 1
            return True
        return False

    def _draw_arena_backdrop(self, shake_x: float, shake_y: float) -> None:
        x0, y0 = self._world_to_screen(0.0, 0.0)
        x0 += shake_x
        y0 += shake_y
        pw = self.vmap.pixel_width * self.scale
        ph = self.vmap.pixel_height * self.scale
        arena_rect = pygame.Rect(int(round(x0)), int(round(y0)), int(round(pw)), int(round(ph)))
        pygame.draw.rect(self.surface, self.ARENA_BG, arena_rect, border_radius=12)

        step = self.vmap.tile_size * self.scale
        start_row = max(0, int(self.cam_y // self.vmap.tile_size) - 1)
        end_row = min(
            self.vmap.height,
            int((self.cam_y + self.cfg.height / self.scale) // self.vmap.tile_size) + 2,
        )
        for r in range(start_row, end_row + 1):
            gy = int(round((r * self.vmap.tile_size - self.cam_y) * self.scale + shake_y))
            if arena_rect.top <= gy <= arena_rect.bottom:
                pygame.draw.line(
                    self.surface,
                    self.ARENA_GRID,
                    (arena_rect.left, gy),
                    (arena_rect.right, gy),
                    1,
                )
        for c in range(self.vmap.width + 1):
            gx = int(round(x0 + c * step))
            pygame.draw.line(
                self.surface,
                self.ARENA_GRID,
                (gx, max(0, arena_rect.top)),
                (gx, min(self.cfg.height, arena_rect.bottom)),
                1,
            )

    def _draw_finish_zones(self, shake_x: float, shake_y: float) -> None:
        cell_px = self.vmap.tile_size * self.scale
        sub = max(10.0, cell_px * 0.5)
        for rect in self.physics.finish_rects:
            sx, sy = self._world_to_screen(rect.x, rect.y)
            sx += shake_x
            sy += shake_y
            rw = rect.w * self.scale
            rh = rect.h * self.scale
            if sy + rh < -40 or sy > self.cfg.height + 40:
                continue

            cols = max(1, int(round(rw / sub)))
            rows = max(1, int(round(rh / sub)))
            cw = rw / cols
            ch = rh / rows
            for r in range(rows):
                for c in range(cols):
                    col = self.FINISH_A if (r + c) % 2 == 0 else self.FINISH_B
                    pygame.draw.rect(
                        self.surface,
                        col,
                        (
                            int(round(sx + c * cw)),
                            int(round(sy + r * ch)),
                            int(round(cw)) + 1,
                            int(round(ch)) + 1,
                        ),
                    )
            pygame.draw.rect(
                self.surface,
                (148, 255, 198),
                (int(round(sx)), int(round(sy)), int(round(rw)), int(round(rh))),
                width=3,
                border_radius=4,
            )

    def _draw_solid_walls(self, shake_x: float, shake_y: float) -> None:
        shadow_off = max(4, int(round(6 * self.scale)))
        radius = max(4, int(round(6 * self.scale)))

        self.shadow_layer.fill((0, 0, 0, 0))
        for rect in self.physics.solid_rects:
            sx, sy = self._world_to_screen(rect.x, rect.y)
            sx += shake_x
            sy += shake_y
            rw = rect.w * self.scale
            rh = rect.h * self.scale
            if sy + rh < -30 or sy > self.cfg.height + 30:
                continue
            pygame.draw.rect(
                self.shadow_layer,
                (*self.WALL_SHADOW, 120),
                (
                    int(round(sx + shadow_off)),
                    int(round(sy + shadow_off)),
                    int(round(rw)),
                    int(round(rh)),
                ),
                border_radius=radius,
            )
        self.surface.blit(self.shadow_layer, (0, 0))

        for rect in self.physics.solid_rects:
            sx, sy = self._world_to_screen(rect.x, rect.y)
            sx += shake_x
            sy += shake_y
            rw = rect.w * self.scale
            rh = rect.h * self.scale
            if sy + rh < -30 or sy > self.cfg.height + 30:
                continue
            r_px = pygame.Rect(
                int(round(sx)), int(round(sy)), int(round(rw)) + 1, int(round(rh)) + 1
            )
            pygame.draw.rect(self.surface, self.WALL_FILL, r_px, border_radius=radius)
            bevel_h = min(max(4, int(round(7 * self.scale))), max(4, r_px.h // 3))
            bevel_rect = pygame.Rect(r_px.left + 2, r_px.top + 2, max(2, r_px.w - 4), bevel_h)
            pygame.draw.rect(
                self.surface,
                self.WALL_TOP,
                bevel_rect,
                border_radius=max(2, radius // 2),
            )
            pygame.draw.rect(
                self.surface, self.WALL_BORDER, r_px, width=2, border_radius=radius
            )

    def _draw_dynamic_doors(self, shake_x: float, shake_y: float) -> None:
        for door in self.physics.doors:
            sx, sy = self._world_to_screen(door.x, door.y)
            sx += shake_x
            sy += shake_y
            rw = door.w * self.scale
            rh = door.h * self.scale
            if sy + rh < -30 or sy > self.cfg.height + 30:
                continue

            is_closing = door.spec.door_type == "closing_door"
            body_col = self.CLOSE_DOOR_COLOR if is_closing else self.OSC_DOOR_COLOR
            rim_col = self.CLOSE_DOOR_RIM if is_closing else self.OSC_DOOR_RIM

            # Carril guía visible en el vano completo.
            rail_rect = pygame.Rect(
                int(round(sx)), int(round(sy)), max(4, int(round(rw))), max(4, int(round(rh)))
            )
            pygame.draw.rect(self.surface, (28, 34, 52), rail_rect, border_radius=6)
            if door.spec.axis == "horizontal":
                mid_y = rail_rect.centery
                for dash_x in range(rail_rect.left + 8, rail_rect.right - 8, 22):
                    pygame.draw.line(
                        self.surface,
                        _mix_color(body_col, (34, 40, 58), 0.55),
                        (dash_x, mid_y),
                        (min(rail_rect.right - 8, dash_x + 12), mid_y),
                        3,
                    )
            else:
                mid_x = rail_rect.centerx
                for dash_y in range(rail_rect.top + 8, rail_rect.bottom - 8, 22):
                    pygame.draw.line(
                        self.surface,
                        _mix_color(body_col, (34, 40, 58), 0.55),
                        (mid_x, dash_y),
                        (mid_x, min(rail_rect.bottom - 8, dash_y + 12)),
                        3,
                    )

            # Barra de espera antes de empezar a cerrarse (puerta de solo cierre).
            if is_closing and self.physics.sim_time < door.spec.start_delay:
                ratio = 1.0 - (self.physics.sim_time / max(0.001, door.spec.start_delay))
                bar_w = max(2, int(round(rail_rect.w * ratio)))
                pygame.draw.rect(
                    self.surface,
                    rim_col,
                    (rail_rect.left, rail_rect.top + 2, bar_w, 4),
                    border_radius=2,
                )

            # Hojas sólidas deslizantes.
            for lx, ly, lw, lh in door.leaf_rects:
                if lw < 2.0 or lh < 2.0:
                    continue
                lsx, lsy = self._world_to_screen(lx, ly)
                lsx += shake_x
                lsy += shake_y
                lr = pygame.Rect(
                    int(round(lsx)),
                    int(round(lsy)),
                    max(4, int(round(lw * self.scale))),
                    max(4, int(round(lh * self.scale))),
                )
                pygame.draw.rect(self.surface, body_col, lr, border_radius=6)
                inner = lr.inflate(-6, -6)
                if inner.w > 4 and inner.h > 4:
                    stripe_col = _mix_color(body_col, (24, 16, 28), 0.38)
                    pygame.draw.rect(self.surface, stripe_col, inner, border_radius=4)
                pygame.draw.rect(self.surface, rim_col, lr, width=2, border_radius=6)

                # Indicador brillante en el borde frontal de cierre.
                if door.spec.axis == "horizontal":
                    edge_x = lr.right - 3 if abs(lx - door.x) < 1.0 else lr.left + 2
                    pygame.draw.line(
                        self.surface, (255, 255, 255), (edge_x, lr.top + 4), (edge_x, lr.bottom - 4), 3
                    )
                else:
                    edge_y = lr.bottom - 3 if abs(ly - door.y) < 1.0 else lr.top + 2
                    pygame.draw.line(
                        self.surface, (255, 255, 255), (lr.left + 4, edge_y), (lr.right - 4, edge_y), 3
                    )

    def _draw_destructible_blocks(self, shake_x: float, shake_y: float) -> None:
        inset = max(1, int(round(2 * self.scale)))
        radius = max(4, int(round(7 * self.scale)))

        for (r, c), block in self.physics.active_blocks.items():
            sx, sy = self._world_to_screen(block.x, block.y)
            sx += shake_x
            sy += shake_y
            size_px = block.size * self.scale
            if sy + size_px < -30 or sy > self.cfg.height + 30:
                continue

            hp = int(self.physics.hp_grid[r, c])
            if hp <= 0:
                continue

            dmg = self.physics.get_block_damage_ratio(r, c)
            flash = self.block_flash.get((r, c), 0.0)
            shield_flash = self.block_shield_flash.get((r, c), 0.0)

            if block.tile_type == "gate":
                base_col = _mix_color(self.GATE_COLOR, (36, 86, 178), dmg * 0.45)
                rim_col = self.GATE_ACCENT
            elif block.owner_color is not None:
                # Bloque breakable exclusivo de un color/corredor.
                base_col = _mix_color(block.owner_color, (20, 24, 34), 0.28 + dmg * 0.24)
                rim_col = _mix_color(block.owner_color, (255, 255, 255), 0.35)
            else:
                tough_t = _clamp((block.max_hp - 1) / 5.0, 0.0, 1.0)
                base_col = _mix_color(self.BREAKABLE_LOW, self.BREAKABLE_HIGH, tough_t)
                base_col = _mix_color(base_col, (56, 30, 38), dmg * 0.35)
                rim_col = _mix_color(base_col, (255, 240, 224), 0.35)

            if flash > 0.0:
                base_col = _mix_color(base_col, (255, 255, 255), flash * 0.72)

            b_rect = pygame.Rect(
                int(round(sx)) + inset,
                int(round(sy)) + inset,
                max(6, int(round(size_px)) - inset * 2),
                max(6, int(round(size_px)) - inset * 2),
            )

            pygame.draw.rect(self.surface, base_col, b_rect, border_radius=radius)

            # Marco interior distintivo para breakables de color exclusivo.
            if block.owner_color is not None:
                inner_frame = b_rect.inflate(-10, -10)
                if inner_frame.w > 6 and inner_frame.h > 6:
                    pygame.draw.rect(
                        self.surface,
                        block.owner_color,
                        inner_frame,
                        width=2,
                        border_radius=max(2, radius - 2),
                    )
                if shield_flash > 0.0:
                    pygame.draw.rect(
                        self.surface,
                        (235, 244, 255),
                        b_rect,
                        width=3,
                        border_radius=radius,
                    )

            if block.tile_type == "gate":
                bar_y1 = b_rect.top + int(b_rect.h * 0.24)
                bar_y2 = b_rect.bottom - int(b_rect.h * 0.24)
                pygame.draw.line(
                    self.surface, rim_col, (b_rect.left + 5, bar_y1), (b_rect.right - 5, bar_y1), 2
                )
                pygame.draw.line(
                    self.surface, rim_col, (b_rect.left + 5, bar_y2), (b_rect.right - 5, bar_y2), 2
                )

            if dmg > 0.0:
                strokes = self._crack_cache.get((r, c), [])
                num_cracks = min(len(strokes), max(1, int(math.ceil(dmg * len(strokes)))))
                crack_col = (18, 16, 24)
                crack_w = 2 if dmg < 0.6 else 3
                for stroke in strokes[:num_cracks]:
                    pts = [
                        (
                            b_rect.left + int(round(px * b_rect.w)),
                            b_rect.top + int(round(py * b_rect.h)),
                        )
                        for px, py in stroke
                    ]
                    pygame.draw.lines(self.surface, crack_col, False, pts, crack_w)

            pygame.draw.rect(self.surface, rim_col, b_rect, width=2, border_radius=radius)

            txt = self.font_block_hp.render(str(hp), True, (255, 255, 255))
            shadow_txt = self.font_block_hp.render(str(hp), True, (16, 18, 28))
            center = b_rect.center
            self.surface.blit(shadow_txt, shadow_txt.get_rect(center=(center[0] + 1, center[1] + 2)))
            self.surface.blit(txt, txt.get_rect(center=center))

    def _draw_trails(self, shake_x: float, shake_y: float) -> None:
        trail_layer = pygame.Surface((self.cfg.width, self.cfg.height), pygame.SRCALPHA)
        for racer in self.physics.racers:
            pts = self.trails[racer.racer_id]
            n = len(pts)
            if n < 2:
                continue
            max_rad = racer.size * self.scale * 0.34
            for idx, (wx, wy) in enumerate(pts):
                t = (idx + 1) / n
                sx, sy = self._world_to_screen(wx, wy)
                sx += shake_x
                sy += shake_y
                if sy < -40 or sy > self.cfg.height + 40:
                    continue
                rad = max(2, int(round(max_rad * t)))
                alpha = int(round(105 * (t ** 1.6)))
                pygame.draw.circle(
                    trail_layer,
                    (*racer.color, alpha),
                    (int(round(sx)), int(round(sy))),
                    rad,
                )
        self.surface.blit(trail_layer, (0, 0))

    def _draw_racers(self, shake_x: float, shake_y: float) -> None:
        leader_id = self.physics.get_leader().racer_id
        for racer in self.physics.racers:
            sx, sy = self._world_to_screen(racer.x, racer.y)
            sx += shake_x
            sy += shake_y
            if sy < -100 or sy > self.cfg.height + 100:
                continue

            base_sprite = self._racer_sprites[racer.racer_id]
            deg = -math.degrees(racer.angle)
            rotated = pygame.transform.rotate(base_sprite, deg)
            rect = rotated.get_rect(center=(int(round(sx)), int(round(sy))))

            if racer.racer_id == leader_id:
                glow_r = int(round(racer.size * self.scale * 0.85))
                glow = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
                pygame.draw.circle(glow, (*racer.color, 65), (glow_r, glow_r), glow_r)
                pygame.draw.circle(glow, (255, 255, 255, 110), (glow_r, glow_r), int(glow_r * 0.78), 2)
                self.surface.blit(
                    glow,
                    glow.get_rect(center=(int(round(sx)), int(round(sy)))),
                )

            shadow = pygame.Surface(rotated.get_size(), pygame.SRCALPHA)
            shadow.blit(rotated, (0, 0))
            shadow.fill((0, 0, 0, 105), special_flags=pygame.BLEND_RGBA_MULT)
            self.surface.blit(shadow, (rect.x + 5, rect.y + 7))

            self.surface.blit(rotated, rect)

    def _draw_effects(self, shake_x: float, shake_y: float) -> None:
        fx_layer = pygame.Surface((self.cfg.width, self.cfg.height), pygame.SRCALPHA)

        for w in self.waves:
            t = _clamp(w.life / w.max_life, 0.0, 1.0)
            sx, sy = self._world_to_screen(w.x, w.y)
            sx += shake_x
            sy += shake_y
            rad = max(2, int(round(w.radius * self.scale)))
            alpha = int(round(220 * t))
            width = max(1, int(round(w.width * t)))
            pygame.draw.circle(
                fx_layer,
                (*w.color, alpha),
                (int(round(sx)), int(round(sy))),
                rad,
                width=width,
            )

        for p in self.particles:
            t = _clamp(p.life / p.max_life, 0.0, 1.0)
            sx, sy = self._world_to_screen(p.x, p.y)
            sx += shake_x
            sy += shake_y
            if sy < -40 or sy > self.cfg.height + 40:
                continue
            alpha = int(round(255 * t))
            size_px = max(2, int(round(p.size * self.scale * (0.45 + 0.55 * t))))
            if p.is_shard:
                shard = pygame.Surface((size_px, size_px), pygame.SRCALPHA)
                pygame.draw.rect(
                    shard, (*p.color, alpha), (0, 0, size_px, size_px), border_radius=2
                )
                rot = pygame.transform.rotate(shard, p.angle)
                fx_layer.blit(rot, rot.get_rect(center=(int(round(sx)), int(round(sy)))))
            else:
                pygame.draw.circle(
                    fx_layer,
                    (*p.color, alpha),
                    (int(round(sx)), int(round(sy))),
                    max(1, size_px // 2),
                )

        self.surface.blit(fx_layer, (0, 0))

    def _draw_hud(self, show_podium: bool = False) -> None:
        bar = pygame.Surface((self.cfg.width - 64, 112), pygame.SRCALPHA)
        pygame.draw.rect(bar, (10, 14, 24, 210), bar.get_rect(), border_radius=18)
        pygame.draw.rect(bar, (76, 94, 130, 140), bar.get_rect(), width=2, border_radius=18)
        self.surface.blit(bar, (32, 34))

        title = self.font_title.render(self.vmap.name.upper(), True, self.TEXT_PRIMARY)
        self.surface.blit(title, (58, 52))

        seed_txt = self.font_small.render(
            f"SEED {self.physics.seed}", True, self.TEXT_MUTED
        )
        self.surface.blit(seed_txt, (58, 96))

        mins = int(self.physics.sim_time // 60)
        secs = self.physics.sim_time % 60
        timer_surf = self.font_timer.render(f"{mins:02d}:{secs:04.1f}", True, self.TEXT_PRIMARY)
        self.surface.blit(
            timer_surf,
            timer_surf.get_rect(right=self.cfg.width - 58, centery=90),
        )

        standings = self.physics.get_standings()[:4]
        if standings:
            chip_w = (self.cfg.width - 64 - 18 * (len(standings) - 1)) // len(standings)
            y_chip = 160
            for idx, racer in enumerate(standings):
                cx = 32 + idx * (chip_w + 18)
                chip = pygame.Surface((chip_w, 46), pygame.SRCALPHA)
                bg_alpha = 225 if idx == 0 else 175
                pygame.draw.rect(
                    chip, (14, 18, 30, bg_alpha), chip.get_rect(), border_radius=12
                )
                border_col = (*racer.color, 210) if idx == 0 else (76, 92, 124, 120)
                pygame.draw.rect(
                    chip, border_col, chip.get_rect(), width=2, border_radius=12
                )
                pygame.draw.rect(chip, racer.color, (10, 12, 22, 22), border_radius=6)
                tag = f"{idx + 1}. {racer.name}"
                if racer.finished:
                    tag = f"{racer.finish_rank}. META"
                lbl = self.font_hud.render(tag, True, self.TEXT_PRIMARY)
                chip.blit(lbl, lbl.get_rect(midleft=(40, 23)))
                self.surface.blit(chip, (cx, y_chip))

        if self.banner is not None and not show_podium:
            t = _clamp(self.banner.life / self.banner.max_life, 0.0, 1.0)
            alpha = int(round(255 * min(1.0, t * 2.5)))
            txt = self.font_banner.render(self.banner.text, True, self.TEXT_PRIMARY)
            bw = txt.get_width() + 56
            bh = txt.get_height() + 26
            pill = pygame.Surface((bw, bh), pygame.SRCALPHA)
            pygame.draw.rect(
                pill, (12, 16, 28, int(alpha * 0.85)), pill.get_rect(), border_radius=16
            )
            pygame.draw.rect(
                pill, (*self.banner.color, alpha), pill.get_rect(), width=3, border_radius=16
            )
            txt.set_alpha(alpha)
            pill.blit(txt, txt.get_rect(center=(bw // 2, bh // 2)))
            self.surface.blit(pill, pill.get_rect(center=(self.cfg.width // 2, 290)))

        if show_podium:
            self._draw_podium_overlay()

    def _draw_podium_overlay(self) -> None:
        overlay = pygame.Surface((self.cfg.width, self.cfg.height), pygame.SRCALPHA)
        overlay.fill((8, 11, 20, 145))
        self.surface.blit(overlay, (0, 0))

        standings = self.physics.get_standings()
        rows = standings[:6]
        card_w = 780
        card_h = 170 + len(rows) * 78
        card = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        pygame.draw.rect(card, (18, 24, 38, 242), card.get_rect(), border_radius=24)
        pygame.draw.rect(card, (104, 128, 174, 210), card.get_rect(), width=3, border_radius=24)

        head = self.font_podium_title.render("RESULTADO FINAL", True, self.TEXT_PRIMARY)
        card.blit(head, head.get_rect(centerx=card_w // 2, top=36))

        sub = self.font_small.render(
            f"{self.vmap.name}  |  seed {self.physics.seed}", True, self.TEXT_MUTED
        )
        card.blit(sub, sub.get_rect(centerx=card_w // 2, top=98))

        y = 148
        for idx, racer in enumerate(rows):
            row_rect = pygame.Rect(40, y, card_w - 80, 62)
            row_bg = (34, 44, 68, 230) if idx == 0 else (26, 33, 52, 200)
            pygame.draw.rect(card, row_bg, row_rect, border_radius=14)
            if idx == 0:
                pygame.draw.rect(card, (*racer.color, 235), row_rect, width=2, border_radius=14)

            pygame.draw.rect(card, racer.color, (62, y + 16, 30, 30), border_radius=7)
            name_surf = self.font_podium_row.render(
                f"{idx + 1}. {racer.name}", True, self.TEXT_PRIMARY
            )
            card.blit(name_surf, name_surf.get_rect(midleft=(110, y + 31)))

            time_str = f"{racer.finish_time:.2f}s" if racer.finish_time is not None else "DNF"
            t_surf = self.font_podium_row.render(
                time_str, True, self.TEXT_MUTED if idx > 0 else racer.color
            )
            card.blit(t_surf, t_surf.get_rect(midright=(card_w - 64, y + 31)))
            y += 76

        self.surface.blit(
            card,
            card.get_rect(center=(self.cfg.width // 2, self.cfg.height // 2)),
        )

    def render_frame(self, show_podium: bool = False) -> pygame.Surface:
        shake_x = self.rng.uniform(-self.shake_mag, self.shake_mag) if self.shake_mag > 0 else 0.0
        shake_y = self.rng.uniform(-self.shake_mag, self.shake_mag) if self.shake_mag > 0 else 0.0

        self.surface.blit(self.bg_surface, (0, 0))
        self._draw_arena_backdrop(shake_x, shake_y)
        self._draw_finish_zones(shake_x, shake_y)
        self._draw_dynamic_doors(shake_x, shake_y)
        self._draw_solid_walls(shake_x, shake_y)
        self._draw_destructible_blocks(shake_x, shake_y)
        self._draw_trails(shake_x, shake_y)
        self._draw_racers(shake_x, shake_y)
        self._draw_effects(shake_x, shake_y)
        self._draw_hud(show_podium=show_podium)
        return self.surface


def render_race_to_mp4(
    validated_map: ValidatedMap,
    seed: int,
    output_path: str | Path,
    render_config: RenderConfig | None = None,
    physics_config: PhysicsConfig | None = None,
    max_seconds: float = 60.0,
    grace_after_winner: float = 3.0,
    end_hold_seconds: float = 2.5,
) -> tuple[RaceSummary, int]:
    cfg = render_config if render_config is not None else RenderConfig()
    physics = RacePhysics(validated_map, seed=seed, config=physics_config)
    renderer = RaceRenderer(physics, config=cfg)

    final_out = Path(output_path)
    final_out.parent.mkdir(parents=True, exist_ok=True)

    mixer: DynamicAudioMixer | None = None
    if cfg.audio_enabled:
        mixer = DynamicAudioMixer(
            seed=seed,
            world_width=float(validated_map.pixel_width),
            config_path=cfg.audio_config_path,
            fallback_mode=cfg.audio_fallback,
            master_volume_override=cfg.master_volume,
            ffmpeg_bin=cfg.ffmpeg_bin,
        )

    use_temp_mux = mixer is not None
    video_target = (
        final_out.with_name(f".{final_out.stem}.tmp_video.mp4")
        if use_temp_mux
        else final_out
    )
    audio_target = final_out.with_name(f".{final_out.stem}.tmp_audio.wav")

    frame_dt = 1.0 / cfg.fps
    max_sim_frames = int(round(max_seconds * cfg.fps))
    grace_frames = int(round(grace_after_winner * cfg.fps))
    hold_frames = max(0, int(round(end_hold_seconds * cfg.fps)))

    first_finish_frame: int | None = None
    sim_frames_done = 0

    try:
        with FFmpegPipeWriter(
            output_path=video_target,
            width=cfg.width,
            height=cfg.height,
            fps=cfg.fps,
            crf=cfg.crf,
            preset=cfg.preset,
            ffmpeg_bin=cfg.ffmpeg_bin,
        ) as writer:
            while sim_frames_done < max_sim_frames:
                if not renderer.consume_hitstop():
                    events = physics.step_frame(substeps=cfg.substeps_per_frame)
                    renderer.process_events(events)
                    if mixer is not None:
                        mixer.record_events(writer.frames_written * frame_dt, events)
                    sim_frames_done += 1

                renderer.update_visuals(frame_dt)
                surf = renderer.render_frame(show_podium=False)
                writer.write_surface(surf)

                if physics.has_winner and first_finish_frame is None:
                    first_finish_frame = sim_frames_done

                if physics.is_race_finished:
                    break

                if (
                    first_finish_frame is not None
                    and (sim_frames_done - first_finish_frame) >= grace_frames
                ):
                    break

            for _ in range(hold_frames):
                events = physics.step_frame(substeps=cfg.substeps_per_frame)
                renderer.process_events(events)
                if mixer is not None:
                    mixer.record_events(writer.frames_written * frame_dt, events)
                renderer.update_visuals(frame_dt)
                surf = renderer.render_frame(show_podium=True)
                writer.write_surface(surf)

            total_frames = writer.frames_written

        if mixer is not None:
            has_audio = mixer.render_wav(audio_target, total_frames * frame_dt)
            if has_audio:
                mux_video_and_audio(
                    video_path=video_target,
                    audio_wav_path=audio_target,
                    output_path=final_out,
                    ffmpeg_bin=cfg.ffmpeg_bin,
                )
            else:
                video_target.replace(final_out)
    finally:
        if use_temp_mux:
            for tmp in (video_target, audio_target):
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

    summary = physics.build_summary()
    return summary, total_frames