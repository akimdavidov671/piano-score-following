from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from align_jiang_batch import available_scores
from run_sync_alignment import AlignmentConfig, audio_chroma, score_chroma

MOVEMENTS = {
    'Movement 2': 'haydn_sonata24_m2',
    'Movement 3': 'haydn_sonata24_m3',
}
HAYDN_PATTERN = 'haydn_sonata24_mv23.*.wav'
DTW_STEPS = np.array([[1, 1], [1, 2], [2, 1], [1, 3], [3, 1]], dtype=np.int64)
DTW_PENALTIES = np.array([0.0, 0.08, 0.08, 0.20, 0.20], dtype=float)


@dataclass
class MovementComparison:
    excerpt: str
    movement: str
    work_id: str
    audio_path: Path
    score_csv: Path
    distance: float
    score_start_s: float
    score_end_s: float
    path: np.ndarray                 # K x 2, (audio frame, score frame)
    audio_chroma: np.ndarray         # 12 x audio frames, coarse rate
    score_chroma: np.ndarray         # 12 x score frames, coarse rate
    aligned_score_chroma: np.ndarray  # 12 x audio frames
    frame_distances: np.ndarray       # 1D, audio frames
    rate: int

    def to_record(self) -> dict:
        return {
            'excerpt': self.excerpt,
            'movement': self.movement,
            'work_id': self.work_id,
            'distance': round(self.distance, 6),
            'nominal_score_start_s': round(self.score_start_s, 3),
            'nominal_score_end_s': round(self.score_end_s, 3),
            'audio_coverage': 'full',
            'status': 'UNVERIFIED_DIAGNOSTIC',
            'audio_file': str(self.audio_path),
            'score_csv': str(self.score_csv),
        }


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.maximum(0, np.asarray(x, dtype=np.float64))
    norms = np.linalg.norm(x, axis=0, keepdims=True)
    return (x / np.maximum(norms, 1e-10)).astype(np.float32)


def _path_to_aligned_score(path: np.ndarray, score: np.ndarray, n_audio: int) -> np.ndarray:
    """Warp score chroma to every audio frame (interpolate skipped DTW frames)."""
    audio_positions = path[:, 0]
    score_positions = path[:, 1]
    unique_audio, starts, counts = np.unique(audio_positions, return_index=True, return_counts=True)
    median_score = np.array([
        np.median(score_positions[i:i + count]) for i, count in zip(starts, counts)
    ], dtype=float)
    continuous_positions = np.interp(np.arange(n_audio), unique_audio, median_score)
    grid = np.arange(score.shape[1], dtype=float)
    warped = np.vstack([np.interp(continuous_positions, grid, score[k]) for k in range(12)])
    return _normalize(warped)


def compare_chroma(audio: np.ndarray, score: np.ndarray, *, rate: int,
                   excerpt: str = 'test', movement: str = 'test',
                   work_id: str = 'test', audio_path: Path = Path('audio.wav'),
                   score_csv: Path = Path('score.csv')) -> MovementComparison:
    """Open-ended score search: all audio must match a contiguous score subsequence.

    We pass the cost matrix as audio-frames x score-frames to librosa. A
    subsequence DTW needs the query on the ROWS; if a score is shorter than
    the audio in nominal frames we fail rather than let librosa transpose
    the query and accidentally search for the score inside the audio.
    """
    import librosa

    a, s = _normalize(audio), _normalize(score)
    if a.ndim != 2 or s.ndim != 2 or a.shape[0] != 12 or s.shape[0] != 12:
        raise ValueError('Both chroma matrices must be (12, frames)')
    if a.shape[1] < 4:
        raise ValueError('Audio has fewer than four coarse frames')
    if a.shape[1] >= s.shape[1]:
        raise ValueError(
            f'Audio has {a.shape[1]} coarse frames, score has {s.shape[1]}. '
            'Subsequence DTW would reverse query/reference roles. Review tempo or '
            'score range rather than using a misleading score match.'
        )
    cost = np.maximum(0, 1.0 - a.T @ s).astype(np.float32)
    _, backwards = librosa.sequence.dtw(
        C=cost, subseq=True, backtrack=True,
        step_sizes_sigma=DTW_STEPS, weights_add=DTW_PENALTIES,
    )
    path = np.asarray(backwards, dtype=np.int64)[::-1]
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise RuntimeError(f'Unexpected warping path shape {path.shape}')
    if path[0, 0] != 0 or path[-1, 0] != a.shape[1] - 1:
        raise RuntimeError('Subsequence DTW failed to cover the full Jiang excerpt')
    if np.any(np.diff(path, axis=0) < 0):
        raise RuntimeError('Non-monotonic DTW path')
    aligned = _path_to_aligned_score(path, s, a.shape[1])
    per_frame = np.clip(1.0 - np.sum(a * aligned, axis=0), 0.0, 1.0)
    return MovementComparison(
        excerpt=excerpt, movement=movement, work_id=work_id,
        audio_path=Path(audio_path), score_csv=Path(score_csv),
        distance=float(np.mean(per_frame)),
        score_start_s=float(path[0, 1] / rate),
        score_end_s=float(path[-1, 1] / rate),
        path=path, audio_chroma=a, score_chroma=s,
        aligned_score_chroma=aligned, frame_distances=per_frame, rate=rate,
    )


def _load_score_features(csv_path: Path, *, cfg: AlignmentConfig, coarse_rate: int):
    notes = pd.read_csv(csv_path, sep=';')
    rate = cfg.feature_rate
    if rate % coarse_rate:
        raise ValueError('coarse_rate must divide the fine feature rate')
    score = score_chroma(notes, feature_rate=rate)[:, ::(rate // coarse_rate)]
    return score


def run_haydn_review(project_root: str | Path, *, coarse_rate: int = 5,
                     output_dir: str | Path | None = None,
                     save: bool = True, verbose: bool = True,
                     audio_paths: Optional[Sequence[str | Path]] = None,
                     cfg: Optional[AlignmentConfig] = None) -> Dict[str, Dict[str, MovementComparison]]:
    """Run six comparisons, write summary/path files, return diagnostics in memory.

    Never updates the original excerpt alignment plan or assigns a movement.
    """
    root = Path(project_root).resolve()
    manifest = root / 'alignment/synctoolbox/score_annotations/score_preparation_manifest.csv'
    ready, _ = available_scores(root, manifest)
    paths = sorted(Path(p) for p in (audio_paths or (root / 'audio/wav').glob(HAYDN_PATTERN)))
    if not paths:
        raise FileNotFoundError(f'No recordings found matching {root / "audio/wav" / HAYDN_PATTERN}')
    if len({p.name for p in paths}) != len(paths):
        raise ValueError('Duplicate audio filenames; each excerpt must have a unique name')
    cfg = cfg or AlignmentConfig()
    if coarse_rate < 1 or cfg.feature_rate % coarse_rate:
        raise ValueError('coarse_rate must divide AlignmentConfig.feature_rate')
    movements: dict[str, tuple[str, Path, np.ndarray]] = {}
    for movement, work_id in MOVEMENTS.items():
        if work_id not in ready:
            raise ValueError(f'Prepared score missing for {movement} ({work_id})')
        score_path = Path(ready[work_id]['score_csv'])
        movements[movement] = (work_id, score_path,
                               _load_score_features(score_path, cfg=cfg, coarse_rate=coarse_rate))
    output = Path(output_dir) if output_dir else root / 'alignment/synctoolbox/haydn_movement_diagnostics'
    results: Dict[str, Dict[str, MovementComparison]] = {}
    records = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        audio, duration = audio_chroma(path, cfg)
        coarse_audio = audio[:, ::(cfg.feature_rate // coarse_rate)]
        results[path.name] = {}
        if verbose:
            print(f'\n{path.name} ({duration:.1f} s)')
        for movement, (work_id, score_path, score) in movements.items():
            result = compare_chroma(
                coarse_audio, score, rate=coarse_rate, excerpt=path.name,
                movement=movement, work_id=work_id,
                audio_path=path, score_csv=score_path,
            )
            results[path.name][movement] = result
            records.append(result.to_record())
            if verbose:
                print(f'  {movement}: distance={result.distance:.3f}, '
                      f'score passage={result.score_start_s:.1f}–{result.score_end_s:.1f} nominal s')
            if save:
                output.mkdir(parents=True, exist_ok=True)
                stem = f'{path.stem}_{work_id}'
                pd.DataFrame({
                    'audio_time_s': result.path[:, 0] / coarse_rate,
                    'score_nominal_time_s': result.path[:, 1] / coarse_rate,
                }).to_csv(output / f'{stem}_dtw_path.csv', index=False)
                np.savez_compressed(
                    output / f'{stem}_features.npz',
                    audio_chroma=result.audio_chroma,
                    aligned_score_chroma=result.aligned_score_chroma,
                    frame_distances=result.frame_distances,
                )
    if save:
        pd.DataFrame(records).to_csv(output / 'haydn_movement_comparison.csv', index=False)
        metadata = {
            'purpose': 'Unverified movement identification, not fine alignment or ground truth',
            'input_score_manifest': str(manifest),
            'distance': 'mean of (1 - cosine_similarity) after subsequence DTW',
            'coarse_rate_hz': coarse_rate,
            'audio_feature_rate_hz': cfg.feature_rate,
            'source': 'run_sync_alignment.audio_chroma and score_chroma',
            'dtw_steps': DTW_STEPS.tolist(),
            'dtw_penalties': DTW_PENALTIES.tolist(),
            'note': 'Do not auto-select the lower-cost movement; verify musical passages.',
        }
        (output / 'haydn_movement_comparison.meta.json').write_text(
            json.dumps(metadata, indent=2) + '\n', encoding='utf-8'
        )
        if verbose:
            print('\nSaved comparison CSV and DTW paths to:', output)
    return results


def plot_chroma_review(results: Mapping[str, MovementComparison], *, excerpt: str = '',
                       max_seconds: Optional[float] = None):
    """Aligned audio/score chroma, same time axis, for BOTH Haydn movements."""
    import matplotlib.pyplot as plt

    if set(results) != set(MOVEMENTS):
        raise ValueError(f'Expected both movements {set(MOVEMENTS)}; got {set(results)}')
    fig, axes = plt.subplots(3, 2, figsize=(15, 9), sharex='col', constrained_layout=True)
    for column, movement in enumerate(MOVEMENTS):
        result = results[movement]
        width = result.audio_chroma.shape[1]
        if max_seconds is not None:
            width = max(1, min(width, int(round(max_seconds * result.rate))))
        extent = (0, width / result.rate, -0.5, 11.5)
        axes[0, column].imshow(result.audio_chroma[:, :width], origin='lower',
                               aspect='auto', extent=extent, vmin=0, vmax=1)
        axes[1, column].imshow(result.aligned_score_chroma[:, :width], origin='lower',
                               aspect='auto', extent=extent, vmin=0, vmax=1)
        tt = np.arange(width) / result.rate
        axes[2, column].plot(tt, result.frame_distances[:width])
        axes[2, column].set_ylim(-0.02, 1.02)
        axes[2, column].grid(alpha=0.25)
        axes[0, column].set_title(f'{movement} — mean distance {result.distance:.3f}\n'
                                  f'nominal score {result.score_start_s:.1f}–{result.score_end_s:.1f} s')
        axes[2, column].set_xlabel('Jiang recording time (s)')
    for row, name in enumerate(('Jiang audio chroma', 'Aligned score chroma', 'Framewise distance (lower = better)')):
        axes[row, 0].set_ylabel(name)
    for r in (0, 1):
        for c in (0, 1):
            axes[r, c].set_yticks(range(12))
            axes[r, c].set_yticklabels(['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'])
    fig.suptitle(f'Haydn movement diagnosis — {excerpt or next(iter(results.values())).excerpt}', fontsize=14)
    return fig


def _score_to_audio_time(note_t: np.ndarray, result: MovementComparison) -> np.ndarray:
    """Map nominal score seconds to audio seconds using DTW score-side knots."""
    path = result.path
    score_idx = path[:, 1]
    audio_idx = path[:, 0]
    unique_scores, starts, counts = np.unique(score_idx, return_index=True, return_counts=True)
    audio_means = np.array([
        np.median(audio_idx[i:i + n]) for i, n in zip(starts, counts)
    ], dtype=float)
    return np.interp(np.asarray(note_t), unique_scores / result.rate,
                     audio_means / result.rate)


def _piano_like_synth(events: Sequence[tuple[float, float, int, float]],
                      *, duration_s: float, sr: int = 12000) -> np.ndarray:
    """Simple additive synth: note pitch/rhythm only, no external soundfont."""
    if duration_s <= 0 or sr < 8000:
        raise ValueError('Invalid playback duration or sample rate')
    out = np.zeros(int(np.ceil(duration_s * sr)), dtype=np.float32)
    for start, end, pitch, velocity in events:
        start = max(0.0, float(start))
        end = min(float(end), duration_s)
        if end <= start or not 0 <= pitch <= 127:
            continue
        idx0 = int(start * sr)
        # A short release tail helps synthesized notes sound less abrupt.
        idx1 = min(len(out), int((end + 0.10) * sr))
        if idx1 <= idx0:
            continue
        tt = np.arange(idx1 - idx0, dtype=np.float32) / sr
        hz = 440.0 * 2.0 ** ((pitch - 69) / 12)
        harmonics = (
            np.sin(2 * np.pi * hz * tt) +
            0.23 * np.sin(2 * np.pi * 2 * hz * tt) +
            0.10 * np.sin(2 * np.pi * 3 * hz * tt)
        )
        attack = np.minimum(1, tt / 0.012)
        decay = np.exp(-1.6 * tt)
        release = np.ones_like(tt)
        after_end = tt > (end - start)
        release[after_end] = np.exp(-25 * (tt[after_end] - (end - start)))
        out[idx0:idx1] += (0.055 * float(velocity) / 80.0 * harmonics * attack * decay * release).astype(np.float32)
    max_abs = float(np.max(np.abs(out))) if len(out) else 0.0
    if max_abs > 0.9:
        out /= (max_abs / 0.9)
    return out


def synthesize_score_preview(result: MovementComparison, *,
                             warped: bool = False, max_seconds: float = 25.0,
                             sample_rate: int = 12000) -> np.ndarray:
    """Create piano-like audio from score notes around the estimated passage.

    If warped=True, the note timings follow the *estimated* DTW path, which
    can make an incorrect candidate sound more similar to Jiang's audio.
    Use the nominal-score player as an independent musical-content check.
    """
    notes = pd.read_csv(result.score_csv, sep=';')
    interval_start = result.score_start_s
    interval_end = result.score_end_s
    if warped:
        seconds = min(max_seconds, result.audio_chroma.shape[1] / result.rate)
    else:
        seconds = min(max_seconds, interval_end - interval_start)
    if seconds <= 0:
        raise ValueError('Selected score passage has no duration')
    events = []
    for note in notes.itertuples(index=False):
        start = float(note.start)
        end = start + float(note.duration)
        if end <= interval_start or start >= interval_end:
            continue
        begin = max(start, interval_start)
        finish = min(end, interval_end)
        if warped:
            mapped = _score_to_audio_time(np.array([begin, finish]), result)
            begin_t, finish_t = float(mapped[0]), float(mapped[1])
        else:
            begin_t, finish_t = begin - interval_start, finish - interval_start
        events.append((begin_t, finish_t, int(note.pitch), float(note.velocity)))
    return _piano_like_synth(events, duration_s=seconds, sr=sample_rate)


def show_audio_players(results: Mapping[str, MovementComparison], *,
                       excerpt_seconds: float = 25.0, include_warped: bool = True,
                       sample_rate: int = 12000):
    """Display one Jiang WAV player, then two synthetic score players per movement."""
    import math
    import soundfile as sf
    from scipy.signal import resample_poly
    from IPython.display import Audio, Markdown, display

    first = next(iter(results.values()))
    audio_path = first.audio_path
    with sf.SoundFile(audio_path) as f:
        orig_sr = f.samplerate
        length = len(f) / orig_sr
        chunk = f.read(frames=int(min(length, excerpt_seconds) * orig_sr),
                       dtype='float32', always_2d=True)
    mono = chunk.mean(axis=1)
    divisor = math.gcd(orig_sr, sample_rate)
    playback = resample_poly(mono, sample_rate // divisor, orig_sr // divisor)
    display(Markdown(f'### Jiang recording: `{audio_path.name}` — first {min(length, excerpt_seconds):.1f} s'))
    display(Audio(playback, rate=sample_rate))
    for movement in MOVEMENTS:
        result = results[movement]
        display(Markdown(f'**{movement}** — candidate score passage '
                         f'{result.score_start_s:.1f}–{result.score_end_s:.1f} nominal seconds, '
                         f'distance {result.distance:.3f}'))
        nominal = synthesize_score_preview(result, max_seconds=excerpt_seconds,
                                          warped=False, sample_rate=sample_rate)
        display(Markdown('*Score rendered at nominal tempo*'))
        display(Audio(nominal, rate=sample_rate))
        if include_warped:
            aligned = synthesize_score_preview(result, max_seconds=excerpt_seconds,
                                               warped=True, sample_rate=sample_rate)
            display(Markdown('*Same score passage warped to estimated Jiang timing (diagnostic only)*'))
            display(Audio(aligned, rate=sample_rate))


def write_reviewed_plan(original_plan: str | Path, output_plan: str | Path,
                        choices: Mapping[str, str], *,
                        project_root: str | Path, overwrite: bool = False) -> Path:
    """COPY the original plan; apply only explicitly selected Haydn movements.

    The original plan is never modified. The destination is safely idempotent:
    rerunning with identical choices succeeds, different choices require
    overwrite=True after review. Other 47 rows remain identical.
    """
    original_plan, output_plan = Path(original_plan).resolve(), Path(output_plan).resolve()
    if original_plan == output_plan:
        raise ValueError('Refusing to overwrite the original excerpt_alignment_plan.csv')
    if not choices:
        raise ValueError('No movement decisions specified; nothing to write')
    valid_names = {f'haydn_sonata24_mv23.{i:03}.wav' for i in range(3)}
    for name, work_id in choices.items():
        if name not in valid_names:
            raise ValueError(f'Unexpected excerpt {name!r}')
        if work_id not in MOVEMENTS.values():
            raise ValueError(f'Unexpected work ID {work_id!r}')
    with original_plan.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {'audio_file', 'work_id', 'source_score', 'score_csv', 'action', 'note'}
        if not required.issubset(fields):
            raise ValueError(f'Original plan missing fields {required - set(fields)}')
        rows = list(reader)
    ready, _ = available_scores(
        Path(project_root).resolve(),
        Path(project_root).resolve() / 'alignment/synctoolbox/score_annotations/score_preparation_manifest.csv',
    )
    seen = set()
    for row in rows:
        name = Path(row['audio_file']).name
        if name not in choices:
            continue
        if row['action'] != 'review':
            raise ValueError(f'Expected {name} to have action=review, found {row["action"]}')
        work_id = choices[name]
        prepared = ready.get(work_id)
        if prepared is None:
            raise ValueError(f'Score missing or excluded in manifest: {work_id}')
        row['work_id'] = work_id
        row['source_score'] = prepared['source_file']
        row['score_csv'] = str(prepared['score_csv'])
        row['action'] = 'ready'
        row['note'] = 'Manually assigned Haydn movement after diagnostic chroma comparison and listening; score passage still unverified'
        seen.add(name)
    if seen != set(choices):
        raise ValueError(f'Decision names absent from the source plan: {set(choices) - seen}')
    output_plan.parent.mkdir(parents=True, exist_ok=True)
    import io
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    candidate_bytes = buffer.getvalue().encode('utf-8')
    if output_plan.exists():
        if output_plan.read_bytes() == candidate_bytes:
            return output_plan  # Already generated, safe for rerunning notebooks
        if not overwrite:
            raise FileExistsError(
                f'{output_plan} exists with different contents; review choices before using overwrite=True'
            )
    output_plan.write_bytes(candidate_bytes)
    return output_plan
