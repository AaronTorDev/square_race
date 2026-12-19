from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
from typing import Literal, Sequence
import wave

import numpy as np

from engine.physics import PhysicsEvent

AudioFallbackMode = Literal["synth", "silent"]

DEFAULT_EVENT_RULES: dict[str, dict] = {
    "bounce": {"files": [], "volume": 0.30, "cooldown": 0.045, "pitch_range": [0.92, 1.12]},
    "bounce_racer": {"files": [], "volume": 0.36, "cooldown": 0.05, "pitch_range": [0.95, 1.10]},
    "block_hit": {"files": [], "volume": 0.52, "cooldown": 0.035, "pitch_range": [0.93, 1.08]},
    "block_blocked": {"files": [], "volume": 0.32, "cooldown": 0.06, "pitch_range": [0.96, 1.05]},
    "block_break": {"files": [], "volume": 0.78, "cooldown": 0.03, "pitch_range": [0.90, 1.10]},
    "gate_open": {"files": [], "volume": 0.85, "cooldown": 0.25, "pitch_range": [1.0, 1.0]},
    "door_close": {"files": [], "volume": 0.42, "cooldown": 0.30, "pitch_range": [0.96, 1.04]},
    "door_open": {"files": [], "volume": 0.38, "cooldown": 0.30, "pitch_range": [0.96, 1.04]},
    "racer_finish": {"files": [], "volume": 0.65, "cooldown": 0.10, "pitch_range": [1.0, 1.06]},
    "winner": {"files": [], "volume": 0.90, "cooldown": 0.50, "pitch_range": [1.0, 1.0]},
}


@dataclass(frozen=True)
class SoundRule:
    """Regla dinámica por tipo de evento físico."""

    files: tuple[Path, ...] = ()
    volume: float = 0.5
    cooldown: float = 0.04
    pitch_min: float = 1.0
    pitch_max: float = 1.0


@dataclass(frozen=True)
class AudioConfig:
    """Configuración cargada desde audio_config.json."""

    sample_rate: int = 48000
    master_volume: float = 0.9
    stereo_pan_strength: float = 0.35
    rules: dict[str, SoundRule] = field(default_factory=dict)


def load_audio_config(config_path: str | Path | None) -> AudioConfig:
    """Carga un audio_config.json si existe; si no, devuelve reglas por defecto."""
    rules_raw = {k: dict(v) for k, v in DEFAULT_EVENT_RULES.items()}
    sample_rate = 48000
    master_volume = 0.9
    stereo_pan = 0.35
    base_dir = Path.cwd()

    if config_path is not None:
        path = Path(config_path)
        if path.is_file():
            base_dir = path.parent
            data = json.loads(path.read_text(encoding="utf-8"))
            sample_rate = int(data.get("sample_rate", sample_rate))
            master_volume = float(data.get("master_volume", master_volume))
            stereo_pan = float(data.get("stereo_pan_strength", stereo_pan))
            for key, entry in data.get("events", {}).items():
                if isinstance(entry, dict):
                    merged = dict(rules_raw.get(key, {}))
                    merged.update(entry)
                    rules_raw[key] = merged

    rules: dict[str, SoundRule] = {}
    for key, spec in rules_raw.items():
        raw_files = spec.get("files", [])
        if isinstance(raw_files, str):
            raw_files = [raw_files]
        resolved_files: list[Path] = []
        for f_item in raw_files:
            if not isinstance(f_item, str) or not f_item.strip():
                continue
            p = Path(f_item)
            if not p.is_absolute():
                p = (base_dir / p).resolve()
            resolved_files.append(p)

        pr = spec.get("pitch_range", [1.0, 1.0])
        p_min = float(pr[0]) if isinstance(pr, list) and len(pr) >= 1 else 1.0
        p_max = float(pr[1]) if isinstance(pr, list) and len(pr) >= 2 else p_min
        if p_max < p_min:
            p_min, p_max = p_max, p_min

        rules[key] = SoundRule(
            files=tuple(resolved_files),
            volume=max(0.0, float(spec.get("volume", 0.5))),
            cooldown=max(0.0, float(spec.get("cooldown", 0.04))),
            pitch_min=max(0.25, p_min),
            pitch_max=min(4.0, p_max),
        )

    return AudioConfig(
        sample_rate=max(16000, sample_rate),
        master_volume=max(0.0, master_volume),
        stereo_pan_strength=max(0.0, min(1.0, stereo_pan)),
        rules=rules,
    )


def _decode_audio_with_ffmpeg(
    file_path: Path, sample_rate: int, ffmpeg_bin: str
) -> np.ndarray:
    """Decodifica cualquier formato soportado por ffmpeg a float32 estéreo."""
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(file_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Error decodificando audio '{file_path}': {err}")

    raw = proc.stdout
    usable_len = (len(raw) // 8) * 8  # 2 canales * 4 bytes float32
    if usable_len <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.frombuffer(raw[:usable_len], dtype=np.float32).reshape(-1, 2).copy()


def _to_stereo(mono: np.ndarray) -> np.ndarray:
    mono_f32 = mono.astype(np.float32, copy=False)
    return np.column_stack((mono_f32, mono_f32))


def _synthesize_fallback(key: str, sr: int, rng: random.Random) -> np.ndarray:
    """Genera SFX procedurales limpios cuando aún no existen archivos externos."""
    def env_exp(n: int, decay: float) -> np.ndarray:
        t = np.linspace(0.0, n / sr, n, endpoint=False)
        attack = np.minimum(1.0, t / 0.0025)
        return attack * np.exp(-t * decay)

    if key in ("bounce", "bounce_solid", "bounce_door", "bounce_breakable"):
        dur = 0.058
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        f0, f1 = (310.0, 145.0) if key != "bounce_door" else (210.0, 95.0)
        freq = np.geomspace(f0, f1, n)
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) * env_exp(n, 48.0) * 0.55
        return _to_stereo(sig)

    if key == "bounce_racer":
        dur = 0.048
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        freq = np.geomspace(480.0, 260.0, n)
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        sig = (0.7 * np.sin(phase) + 0.3 * np.sin(phase * 2.0)) * env_exp(n, 58.0) * 0.5
        return _to_stereo(sig)

    if key == "block_hit":
        dur = 0.075
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        tone = np.sin(2.0 * math.pi * 240.0 * t) * env_exp(n, 42.0) * 0.5
        noise = np.array([rng.uniform(-1.0, 1.0) for _ in range(n)], dtype=np.float32)
        crisp = np.convolve(noise, np.array([0.5, -0.5], dtype=np.float32), mode="same")
        sig = tone + crisp * env_exp(n, 55.0) * 0.45
        return _to_stereo(sig)

    if key == "block_blocked":
        dur = 0.09
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        sig = (
            0.55 * np.sin(2.0 * math.pi * 880.0 * t)
            + 0.45 * np.sin(2.0 * math.pi * 1320.0 * t)
        ) * env_exp(n, 40.0) * 0.28
        return _to_stereo(sig)

    if key == "block_break":
        dur = 0.22
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        thump_f = np.geomspace(210.0, 58.0, n)
        thump = np.sin(2.0 * math.pi * np.cumsum(thump_f) / sr) * env_exp(n, 22.0) * 0.65
        noise = np.array([rng.uniform(-1.0, 1.0) for _ in range(n)], dtype=np.float32)
        shatter = noise * env_exp(n, 16.0) * 0.45
        sparkle = np.sin(2.0 * math.pi * 1180.0 * t) * env_exp(n, 24.0) * 0.14
        return _to_stereo(thump + shatter + sparkle)

    if key == "gate_open":
        dur = 0.34
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        half = n // 2
        sig = np.zeros(n, dtype=np.float32)
        sig[:half] = np.sin(2.0 * math.pi * 523.25 * t[:half]) * env_exp(half, 10.0)
        sig[half:] = np.sin(2.0 * math.pi * 783.99 * t[: n - half]) * env_exp(n - half, 9.0)
        return _to_stereo(sig * 0.55)

    if key in ("door_close", "door_open"):
        dur = 0.18
        n = int(sr * dur)
        f0, f1 = (190.0, 92.0) if key == "door_close" else (105.0, 215.0)
        freq = np.geomspace(f0, f1, n)
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) * env_exp(n, 16.0) * 0.35
        return _to_stereo(sig)

    if key == "racer_finish":
        dur = 0.22
        n = int(sr * dur)
        t = np.linspace(0.0, dur, n, endpoint=False)
        sig = (
            0.7 * np.sin(2.0 * math.pi * 659.25 * t)
            + 0.3 * np.sin(2.0 * math.pi * 987.77 * t)
        ) * env_exp(n, 12.0) * 0.45
        return _to_stereo(sig)

    if key == "winner":
        dur = 0.68
        n = int(sr * dur)
        notes = (523.25, 659.25, 783.99, 1046.50)
        sig = np.zeros(n, dtype=np.float32)
        step = int(sr * 0.085)
        for idx, freq in enumerate(notes):
            start = idx * step
            ln = n - start
            if ln <= 0:
                continue
            tn = np.linspace(0.0, ln / sr, ln, endpoint=False)
            sig[start:] += (
                0.75 * np.sin(2.0 * math.pi * freq * tn)
                + 0.25 * np.sin(2.0 * math.pi * freq * 2.0 * tn)
            ) * env_exp(ln, 5.5) * 0.28
        return _to_stereo(sig)

    return np.zeros((0, 2), dtype=np.float32)


def _resample_pitch(buf: np.ndarray, rate: float) -> np.ndarray:
    if abs(rate - 1.0) < 0.005 or len(buf) < 4:
        return buf
    out_len = max(2, int(round(len(buf) / rate)))
    x_old = np.arange(len(buf), dtype=np.float64)
    x_new = np.linspace(0.0, len(buf) - 1, out_len, dtype=np.float64)
    left = np.interp(x_new, x_old, buf[:, 0])
    right = np.interp(x_new, x_old, buf[:, 1])
    return np.column_stack((left, right)).astype(np.float32)


class DynamicAudioMixer:
    """Acumula eventos con tiempo exacto de video y mezcla una pista estéreo WAV."""

    def __init__(
        self,
        seed: int,
        world_width: float,
        config_path: str | Path | None = None,
        fallback_mode: AudioFallbackMode = "synth",
        master_volume_override: float | None = None,
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        resolved = shutil.which(ffmpeg_bin)
        if resolved is None:
            raise RuntimeError(f"No se encontró '{ffmpeg_bin}' en el PATH.")
        self.ffmpeg_bin = resolved
        self.fallback_mode = fallback_mode
        self.world_width = max(1.0, float(world_width))
        self.rng = random.Random(int(seed) ^ 0xA1B2C3D4)
        self.config = load_audio_config(config_path)
        self.master_volume = (
            max(0.0, float(master_volume_override))
            if master_volume_override is not None
            else self.config.master_volume
        )

        self._cache: dict[str, list[np.ndarray]] = {}
        self._last_played: dict[str, float] = {}
        self._scheduled: list[tuple[float, str, float, float]] = []  # (t_sec, key, pan, gain)

        self._preload_samples()

    def _preload_samples(self) -> None:
        sr = self.config.sample_rate
        for key, rule in self.config.rules.items():
            loaded: list[np.ndarray] = []
            for fpath in rule.files:
                if fpath.is_file():
                    buf = _decode_audio_with_ffmpeg(fpath, sr, self.ffmpeg_bin)
                    if len(buf) > 0:
                        loaded.append(buf)
            if not loaded and self.fallback_mode == "synth":
                synth = _synthesize_fallback(key, sr, self.rng)
                if len(synth) > 0:
                    loaded.append(synth)
            if loaded:
                self._cache[key] = loaded

    def _resolve_event_key(self, ev: PhysicsEvent) -> str | None:
        if ev.kind == "bounce":
            specific = f"bounce_{ev.tile_type}" if ev.tile_type else ""
            if specific and specific in self._cache:
                return specific
            return "bounce" if "bounce" in self._cache else None
        if ev.kind == "block_hit":
            return "block_hit" if "block_hit" in self._cache else None
        if ev.kind == "block_blocked":
            return "block_blocked" if "block_blocked" in self._cache else None
        if ev.kind == "block_break":
            return "block_break" if "block_break" in self._cache else None
        if ev.kind == "gate_open":
            return "gate_open" if "gate_open" in self._cache else None
        if ev.kind == "door_state":
            if ev.door_state == "closing" and "door_close" in self._cache:
                return "door_close"
            if ev.door_state == "opening" and "door_open" in self._cache:
                return "door_open"
            return None
        if ev.kind == "racer_finish":
            if ev.rank == 1 and "winner" in self._cache:
                return "winner"
            return "racer_finish" if "racer_finish" in self._cache else None
        return None

    def record_events(self, video_time_sec: float, events: Sequence[PhysicsEvent]) -> None:
        """Programa SFX usando el tiempo real del video (sincronizado incluso con hitstop)."""
        for ev in events:
            key = self._resolve_event_key(ev)
            if key is None:
                continue
            rule = self.config.rules.get(key) or self.config.rules.get("bounce")
            if rule is None:
                continue

            last_t = self._last_played.get(key, -999.0)
            if video_time_sec - last_t < rule.cooldown:
                continue
            self._last_played[key] = video_time_sec

            norm_x = max(0.0, min(1.0, ev.x / self.world_width))
            pan = (norm_x * 2.0 - 1.0) * self.config.stereo_pan_strength
            gain = rule.volume
            if key.startswith("bounce") and ev.impact_speed > 0.0:
                gain *= max(0.45, min(1.15, ev.impact_speed / 560.0))

            self._scheduled.append((video_time_sec, key, pan, gain))

    @property
    def scheduled_count(self) -> int:
        return len(self._scheduled)

    def render_wav(self, output_wav: str | Path, total_duration_sec: float) -> bool:
        """Renderiza la mezcla estéreo con soft-limiter a un WAV PCM de 16 bits."""
        if not self._scheduled or self.master_volume <= 0.0:
            return False

        sr = self.config.sample_rate
        total_samples = max(1, int(math.ceil(total_duration_sec * sr)))
        mix = np.zeros((total_samples, 2), dtype=np.float32)

        for t_sec, key, pan, gain in self._scheduled:
            variants = self._cache.get(key)
            if not variants:
                continue
            sample = variants[self.rng.randrange(len(variants))]
            rule = self.config.rules.get(key)
            if rule is not None and rule.pitch_max > rule.pitch_min:
                rate = self.rng.uniform(rule.pitch_min, rule.pitch_max)
                sample = _resample_pitch(sample, rate)

            start = int(round(t_sec * sr))
            if start < 0 or start >= total_samples:
                continue
            end = min(total_samples, start + len(sample))
            chunk_len = end - start
            if chunk_len <= 0:
                continue

            # Paneo de potencia constante.
            angle = (pan + 1.0) * (math.pi * 0.25)
            gain_l = math.cos(angle) * gain
            gain_r = math.sin(angle) * gain

            mix[start:end, 0] += sample[:chunk_len, 0] * gain_l
            mix[start:end, 1] += sample[:chunk_len, 1] * gain_r

        mix *= self.master_volume
        # Soft-limiter suave para evitar clipping con múltiples impactos simultáneos.
        peak = float(np.max(np.abs(mix)))
        if peak > 0.88:
            mix = np.tanh(mix * 1.15) / math.tanh(1.15) * 0.92
        pcm = np.clip(mix, -0.99, 0.99)
        pcm_i16 = (pcm * 32767.0).astype(np.int16)

        wav_path = Path(output_wav)
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_i16.tobytes())
        return True


def mux_video_and_audio(
    video_path: str | Path,
    audio_wav_path: str | Path,
    output_path: str | Path,
    ffmpeg_bin: str = "ffmpeg",
) -> None:
    """Combina video H.264 sin recodificar (-c:v copy) con audio AAC 192 kbps."""
    resolved = shutil.which(ffmpeg_bin)
    if resolved is None:
        raise RuntimeError(f"No se encontró '{ffmpeg_bin}' en el PATH.")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolved,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(audio_wav_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_p),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Error al mezclar audio y video con ffmpeg: {err}")