from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class AlignmentConfig:
    audio_sr: int = 22050
    feature_rate: int = 50
    coarse_rate: int = 10
    bpm_override: Optional[float] = None  # Must agree with prepared score metadata if used
    start_q: Optional[float] = None  # provide BOTH bounds to bypass localization
    end_q: Optional[float] = None
    score_padding_q: float = 0.5
    plot_dpi: int = 150


@dataclass
class AlignmentResult:
    audio_path: Path
    score_path: Path
    result_dir: Path
    selected_quarters: Tuple[float, float]
    localization_source: str
    path: np.ndarray                 # (2,N): audio frame index, local score frame index
    audio_chroma: np.ndarray         # 12 x frames
    local_score_chroma: np.ndarray   # 12 x frames
    coarse_path: Optional[np.ndarray]
    note_estimates: pd.DataFrame
    local_annotation: pd.DataFrame
    original_quarter_path: np.ndarray
    feature_rate: int
    audio_duration_s: float
    settings: dict


def _check_config(cfg: AlignmentConfig) -> None:
    if cfg.audio_sr < 8000 or cfg.feature_rate < 1 or cfg.coarse_rate < 1:
        raise ValueError('Audio sample rate and feature rates must be positive; audio_sr must be >=8000')
    if cfg.audio_sr // cfg.feature_rate < 1 or cfg.feature_rate % cfg.coarse_rate:
        raise ValueError('feature_rate must be a multiple of coarse_rate and <= audio_sr')
    if (cfg.start_q is None) != (cfg.end_q is None):
        raise ValueError('Specify both start_q and end_q, or neither')
    if cfg.start_q is not None and not cfg.start_q < cfg.end_q:
        raise ValueError('start_q must be below end_q')
    if cfg.score_padding_q < 0:
        raise ValueError('score_padding_q must be >= 0')


def normalize_chroma(chroma: np.ndarray) -> np.ndarray:
    """Normalize each 12-bin chroma vector; silent frames stay zero."""
    c = np.maximum(np.asarray(chroma, dtype=np.float32), 0)
    if c.ndim != 2 or c.shape[0] != 12:
        raise ValueError('Expected chroma shape (12, frames)')
    norm = np.linalg.norm(c, axis=0, keepdims=True)
    return c / np.maximum(norm, 1e-8)


def score_chroma(notes: pd.DataFrame, *, feature_rate: int = 50) -> np.ndarray:
    """Chroma from prepared note intervals; explicit nominal score timeline."""
    needed = {'start', 'duration', 'pitch', 'velocity'}
    if not needed.issubset(notes.columns):
        raise ValueError(f'Note table missing columns {sorted(needed - set(notes.columns))}')
    if notes.empty:
        raise ValueError('Score annotation has no ordinary notes')
    last_time = float((notes['start'] + notes['duration']).max())
    if not np.isfinite(last_time) or last_time <= 0:
        raise ValueError('Invalid score duration')
    n_frames = int(np.ceil(last_time * feature_rate)) + 1
    f = np.zeros((12, n_frames), dtype=np.float32)
    for r in notes.itertuples(index=False):
        start = float(r.start)
        duration = float(r.duration)
        pitch = int(r.pitch)
        velocity = float(r.velocity)
        if start < 0 or duration <= 0 or not 0 <= pitch <= 127 or not np.isfinite([start, duration, velocity]).all():
            raise ValueError(f'Invalid score note {r}')
        left = max(0, int(np.floor(start * feature_rate)))
        right = min(n_frames, max(left + 1, int(np.ceil((start + duration) * feature_rate))))
        f[pitch % 12, left:right] += velocity / 127.0
    # Mild smoothing reduces dependence on exact score onsets.
    f = gaussian_filter1d(f, sigma=1.0, axis=1)
    return normalize_chroma(f)


def audio_chroma(audio_path: Path, cfg: AlignmentConfig):
    import librosa
    audio, sr = librosa.load(str(audio_path), sr=cfg.audio_sr, mono=True)
    if len(audio) < 2 * sr:
        raise ValueError(f'Audio must be at least two seconds long: {audio_path}')
    hop = int(round(sr / cfg.feature_rate))
    if abs(sr / hop - cfg.feature_rate) > 1e-10:
        raise ValueError('For reliable time coordinates, audio_sr must be divisible by feature_rate')
    # The input is originally 8 kHz, so resampling does not restore frequencies above 4 kHz.
    n_fft = 4096
    c = librosa.feature.chroma_stft(y=audio, sr=sr, n_fft=n_fft, hop_length=hop)
    return normalize_chroma(c), len(audio) / sr


def subsequence_dtw(distance: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fixed-orientation subsequence DTW on a local cost matrix.

    Rows are query (audio) frames; columns are reference (score) frames.
    All query frames are covered, with free reference start and end.
    Returns total cost, chronological (L, 2) path, accumulated cost matrix.
    Standard unweighted diagonal, vertical and horizontal steps are used.
    """
    c = np.ascontiguousarray(distance, dtype=np.float64)
    if c.ndim != 2 or not all(c.shape):
        raise ValueError('Expected a nonempty two-dimensional cost matrix')
    if not np.isfinite(c).all() or np.any(c < 0):
        raise ValueError('Costs must be finite and nonnegative')
    d = _accumulate_subsequence(c)
    n, m = c.shape
    i, j = n, int(np.argmin(d[n, 1:])) + 1
    cost = float(d[i, j])
    path = []
    while i > 0:
        path.append((i - 1, j - 1))
        # Same predecessor order as the recurrence; diagonal wins ties.
        move = int(np.argmin((d[i-1, j-1], d[i-1, j], d[i, j-1])))
        if move == 0:
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    path = np.asarray(path[::-1], dtype=np.int64)
    if path[0, 0] != 0 or path[-1, 0] != n - 1 or np.any(np.diff(path, axis=0) < 0):
        raise RuntimeError('Invalid subsequence path: query coverage or monotonicity failed')
    return cost, path, d[1:, 1:]


def _accumulate_subsequence_impl(c):
    n, m = c.shape
    d = np.full((n + 1, m + 1), np.inf)
    d[0, :] = 0.0  # free start anywhere in reference
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = c[i-1, j-1] + min(d[i-1, j-1], d[i-1, j], d[i, j-1])
    return d


# Numba accelerates the recurrence without changing its mathematical result.
from numba import njit
_accumulate_subsequence = njit(cache=True)(_accumulate_subsequence_impl)


def locate_score_passage(audio_features: np.ndarray, full_score_features: np.ndarray,
                         cfg: AlignmentConfig, start_q: float, end_q: float,
                         bpm: float):
    """Coarse subsequence DTW: query is always audio; target is full score."""
    sub = cfg.feature_rate // cfg.coarse_rate
    a = audio_features[:, ::sub]
    s = full_score_features[:, ::sub]
    if a.shape[1] > 2000 or s.shape[1] > 16000:
        raise ValueError('Coarse search too large; provide --start-q/--end-q or reduce feature durations')
    distance = np.clip(1.0 - a.T @ s, 0.0, 1.0)
    _, path, _ = subsequence_dtw(distance)
    b = float(path[0, 1]) / cfg.coarse_rate
    e = float(path[-1, 1]) / cfg.coarse_rate
    q0 = max(start_q, start_q + b * bpm / 60.0 - cfg.score_padding_q)
    q1 = min(end_q, start_q + e * bpm / 60.0 + cfg.score_padding_q)
    if q1 - q0 < 0.5:
        raise ValueError('Automatically selected passage is too short; select the score passage manually')
    return (q0, q1), path


def _map_score_to_audio(wp: np.ndarray, score_times_s: np.ndarray, rate: float) -> np.ndarray:
    """Map nominal score times to audio seconds without out-of-range extrapolation."""
    # Repeated score-frame observations are merged by median audio time.
    pairs = pd.DataFrame({'score': wp[1].astype(int), 'audio': wp[0].astype(int)})
    grouped = pairs.groupby('score', sort=True)['audio'].median()
    score_knots = grouped.index.to_numpy(dtype=float) / rate
    audio_knots = grouped.to_numpy(dtype=float) / rate
    result = np.full(len(score_times_s), np.nan, dtype=float)
    valid = (score_times_s >= score_knots[0]) & (score_times_s <= score_knots[-1])
    result[valid] = np.interp(score_times_s[valid], score_knots, audio_knots)
    return result


def run_alignment(score_csv: Path | str, audio_wav: Path | str,
                  result_dir: Path | str, cfg: AlignmentConfig = AlignmentConfig(),
                  *, refine_function=None) -> AlignmentResult:
    """Run pilot and save outputs. `refine_function` reserved for unit tests."""
    _check_config(cfg)
    score_csv, audio_wav, result_dir = Path(score_csv), Path(audio_wav), Path(result_dir)
    meta_path = score_csv.with_name(score_csv.stem + '.meta.json')
    for path in (score_csv, audio_wav, meta_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    annotation = pd.read_csv(score_csv, sep=';')
    with meta_path.open(encoding='utf-8') as f:
        meta = json.load(f)
    score_start_q = float(Fraction(meta['score_start_quarter_absolute']))
    score_end_q = float(Fraction(meta['score_end_quarter_absolute']))
    bpm = float(Fraction(meta['bpm_nominal']))
    if cfg.bpm_override is not None and not np.isclose(cfg.bpm_override, bpm):
        raise ValueError('BPM override disagrees with score annotation; regenerate the score CSV at the desired tempo first')
    if not (bpm > 0 and score_end_q > score_start_q):
        raise ValueError('Invalid score metadata')

    f_audio, audio_duration = audio_chroma(audio_wav, cfg)
    f_full_score = score_chroma(annotation, feature_rate=cfg.feature_rate)
    coarse_path = None
    if cfg.start_q is None:
        (start_q, end_q), coarse_path = locate_score_passage(
            f_audio, f_full_score, cfg, score_start_q, score_end_q, bpm,
        )
        localization = 'automatic_subsequence_DTW_unverified'
    else:
        start_q, end_q = float(cfg.start_q), float(cfg.end_q)
        if start_q < score_start_q or end_q > score_end_q:
            raise ValueError(f'Chosen passage [{start_q},{end_q}] lies outside prepared score [{score_start_q},{score_end_q}]')
        localization = 'manually_specified_quarter_bounds'

    # Import the user's tested module: it retains note identity and absolute score positions.
    from prepare_excerpt import prepare_excerpt
    source_notes = Path(meta['source_note_csv'])
    if not source_notes.is_file():
        raise FileNotFoundError('Original note-level CSV not available at metadata path: ' + str(source_notes))
    result_dir.mkdir(parents=True, exist_ok=True)
    local_score_path = result_dir / f'{audio_wav.stem}.score_segment.csv'
    prepared = prepare_excerpt(source_notes, local_score_path,
                               start_quarter=str(start_q), end_quarter=str(end_q),
                               bpm=str(bpm), excerpt_id=audio_wav.name)
    local_notes = pd.read_csv(prepared.annotation_csv, sep=';')
    local_mapping = pd.read_csv(prepared.mapping_csv)
    f_local_score = score_chroma(local_notes, feature_rate=cfg.feature_rate)

    # SyncToolbox's reference algorithm; deliberately start with chroma-only
    # features so the first alignment can be examined before adding onset/DLNCO.
    if refine_function is None:
        try:
            from synctoolbox.dtw.mrmsdtw import sync_via_mrmsdtw
            from synctoolbox.feature.chroma import quantize_chroma
        except ImportError as exc:
            raise ImportError('synctoolbox is not importable in this Python environment. Install it in the notebook kernel environment.') from exc
        wp = sync_via_mrmsdtw(
            f_chroma1=quantize_chroma(f_audio),
            f_chroma2=quantize_chroma(f_local_score),
            input_feature_rate=cfg.feature_rate,
            step_weights=np.array([1.5, 1.5, 2.0]),
            threshold_rec=10**6,
            verbose=False,
        )
    else:
        wp = refine_function(f_audio, f_local_score, cfg.feature_rate)
    wp = np.asarray(wp)
    if wp.ndim != 2 or wp.shape[0] != 2 or wp.shape[1] < 2:
        raise RuntimeError(f'Unexpected SyncToolbox path shape {wp.shape}; expected 2 x N')
    if not np.isfinite(wp).all() or np.any(wp < 0) or not np.all(np.diff(wp, axis=1) >= 0):
        raise RuntimeError('Non-monotonic, negative, or non-finite warping path')
    if wp[0].max() >= f_audio.shape[1] or wp[1].max() >= f_local_score.shape[1]:
        raise RuntimeError('Warping path exceeds feature sequence bounds')
    score_path_seconds = wp[1] / cfg.feature_rate
    audio_path_seconds = wp[0] / cfg.feature_rate
    original_quarter_path = start_q + score_path_seconds * bpm / 60.0
    estimated = _map_score_to_audio(wp, local_notes['start'].to_numpy(dtype=float), cfg.feature_rate)
    local_mapping['estimated_performance_onset_s'] = estimated
    local_mapping['review_status'] = 'unverified'

    settings = {
        'method': 'chroma-only SyncToolbox MrMsDTW; coarse fixed-orientation subsequence DTW if range unspecified',
        'status': 'unverified_not_ground_truth',
        'audio_file': str(audio_wav.resolve()),
        'full_score_annotation': str(score_csv.resolve()),
        'source_note_csv': str(source_notes.resolve()),
        'local_score_annotation': str(prepared.annotation_csv.resolve()),
        'local_score_mapping': str(prepared.mapping_csv.resolve()),
        'nominal_bpm': bpm,
        'feature_rate_hz': cfg.feature_rate,
        'coarse_rate_hz': cfg.coarse_rate,
        'audio_processing_sr_hz': cfg.audio_sr,
        'selected_score_start_quarter': start_q,
        'selected_score_end_quarter': end_q,
        'localization': localization,
        'estimated_onsets_in_path': int(np.isfinite(estimated).sum()),
        'total_note_rows': int(len(local_mapping)),
        'notes': 'Do not use as evaluation ground truth until score passage and timings have been checked.',
    }
    np.save(result_dir / f'{audio_wav.stem}.warping_path.npy', wp)
    pd.DataFrame({
        'audio_time_s': audio_path_seconds,
        'local_nominal_score_time_s': score_path_seconds,
        'absolute_score_quarter': original_quarter_path,
    }).to_csv(result_dir / f'{audio_wav.stem}.warping_path.csv', index=False)
    local_mapping.to_csv(result_dir / f'{audio_wav.stem}.note_onset_estimates.csv', index=False)
    (result_dir / f'{audio_wav.stem}.settings.json').write_text(
        json.dumps(settings, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    res = AlignmentResult(
        audio_path=audio_wav, score_path=score_csv, result_dir=result_dir,
        selected_quarters=(start_q, end_q), localization_source=localization,
        path=wp, audio_chroma=f_audio, local_score_chroma=f_local_score,
        coarse_path=coarse_path, note_estimates=local_mapping, local_annotation=local_notes,
        original_quarter_path=original_quarter_path, feature_rate=cfg.feature_rate,
        audio_duration_s=audio_duration, settings=settings,
    )
    return res


def plot_alignment(result: AlignmentResult, *, save=True):
    """Return a three-panel Matplotlib figure for manual inspection."""
    import matplotlib.pyplot as plt
    wp = result.path
    rate = result.feature_rate
    audio_s, local_s = wp[0] / rate, wp[1] / rate
    times = result.note_estimates['estimated_performance_onset_s'].to_numpy(dtype=float)
    pitch_class = result.local_annotation['pitch'].to_numpy(dtype=int) % 12
    valid = np.isfinite(times)
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), constrained_layout=True)
    axes[0].plot(local_s, audio_s, lw=1.3)
    axes[0].set(xlabel='Local nominal score time (seconds)', ylabel='Recording time (seconds)',
                title='SyncToolbox warping path (estimated)')
    axes[0].grid(alpha=0.25)
    axes[1].plot(audio_s, result.original_quarter_path, lw=1.3)
    axes[1].set(xlabel='Recording time (seconds)', ylabel='Absolute score position (quarter notes)',
                title='Estimated score progression in Jiang audio')
    axes[1].grid(alpha=0.25)
    axes[2].imshow(result.audio_chroma, origin='lower', aspect='auto',
                   extent=[0, result.audio_chroma.shape[1] / rate, -0.5, 11.5])
    axes[2].scatter(times[valid], pitch_class[valid], s=10, marker='o',
                    facecolors='white', edgecolors='black', linewidths=0.3, alpha=0.7)
    axes[2].set(xlabel='Recording time (seconds)', ylabel='Pitch class (C=0)',
                title=f'Audio chroma and estimated score-note onsets ({int(valid.sum())}/{len(valid)})')
    axes[2].set_yticks(range(12), ['C','C♯','D','D♯','E','F','F♯','G','G♯','A','A♯','B'])
    if save:
        path = result.result_dir / f'{result.audio_path.stem}.diagnostics.png'
        fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig


def plot_localization(result: AlignmentResult, *, save=True):
    """Show coarse score-localization path (when automatic localization used)."""
    import matplotlib.pyplot as plt
    if result.coarse_path is None:
        return None
    cp = result.coarse_path
    coarse_rate = result.settings['coarse_rate_hz']
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(cp[:, 1] / coarse_rate, cp[:, 0] / coarse_rate)
    ax.set(title='Automatic excerpt localization (provisional)',
           xlabel='Full score nominal time (s)', ylabel='Jiang audio time (s)')
    ax.grid(alpha=0.25)
    if save:
        fig.savefig(result.result_dir / f'{result.audio_path.stem}.localization.png',
                    dpi=150, bbox_inches='tight')
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--score', type=Path, required=True, help='Prepared score annotation CSV')
    p.add_argument('--audio', type=Path, required=True, help='Jiang WAV excerpt')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start-q', type=float, help='Absolute start in quarter notes (skip coarse localization)')
    p.add_argument('--end-q', type=float, help='Absolute end in quarter notes (skip coarse localization)')
    args = p.parse_args(argv)
    cfg = AlignmentConfig(start_q=args.start_q, end_q=args.end_q)
    result = run_alignment(args.score, args.audio, args.out, cfg)
    fig = plot_alignment(result)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print('Selected score passage:', result.selected_quarters)
    print('Method:', result.localization_source)
    print('Saved automatic, unverified outputs to:', result.result_dir)


if __name__ == '__main__':
    main()
