#!/usr/bin/env python3
"""Independent, full-movement Haydn score listening for Jiang's mv23 excerpts.

Put this file in PW/alignment/synctoolbox/ beside haydn_movement_review.py.
Uses the existing prepared *complete* score annotations (movements 2 and 3),
with their nominal BPMs. Does not use any DTW path, excerpt localization,
or Jiang recording to produce the synthesized scores.

The full-length WAVs go to alignment/synctoolbox/haydn_movement_diagnostics/
full_movement_audio.  Only those files and their render metadata are written;
excerpt_alignment_plan.csv and other annotation inputs are NEVER changed.

Importable functions:
  render_full_movements(project_root)       -> dict[label, RenderedMovement]
  show_full_movement_players(rendered, ...) -> displays seekable HTML audio players
  nominal_span_to_quarters(rendered_item, start, end, padding_s=6)
  write_manual_passage_plan(original_plan, output_plan, rendered, decisions)

Time values can be seconds or 'MM:SS' strings. Returned quarter positions
are absolute positions in the original prepared score, appropriate for
start_q and end_q in a separate reviewed excerpt plan.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
import soundfile as sf

from align_jiang_batch import available_scores
from haydn_movement_review import MOVEMENTS, _piano_like_synth

TimeValue = Union[float, int, str]


@dataclass(frozen=True)
class RenderedMovement:
    label: str
    work_id: str
    wav_path: Path
    score_csv: Path
    bpm_nominal: float
    score_start_quarter: float
    score_end_quarter: float
    nominal_duration_s: float
    sample_rate: int


def parse_time(value: TimeValue) -> float:
    """Convert seconds or M:SS(.sss) / H:MM:SS into a nominal time in seconds."""
    if isinstance(value, bool):
        raise ValueError('A time may not be a boolean')
    if isinstance(value, str):
        parts = value.strip().split(':')
        if len(parts) == 1:
            seconds = float(parts[0])
        elif len(parts) in (2, 3):
            if any(not p for p in parts):
                raise ValueError(f'Invalid time: {value!r}')
            nums = [float(p) for p in parts]
            if nums[-1] >= 60 or nums[-1] < 0 or (len(nums) == 3 and not 0 <= nums[-2] < 60):
                raise ValueError(f'Invalid minutes/seconds in {value!r}')
            seconds = nums[-1] + 60 * nums[-2]
            if len(nums) == 3:
                seconds += 3600 * nums[0]
        else:
            raise ValueError(f'Invalid time: {value!r}')
    else:
        seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f'Invalid time: {value!r}')
    return seconds


def render_full_movements(project_root: str | Path, *,
                          output_dir: str | Path | None = None,
                          sample_rate: int = 12000,
                          overwrite: bool = False) -> dict[str, RenderedMovement]:
    """Write complete, no-DTW synthetic scores for Haydn movements 2 and 3.

    If the outputs already exist, reject mismatched source metadata instead of
    silently returning an outdated rendering. Set overwrite=True explicitly to
    regenerate, for example after re-preparing scores at a different tempo.
    """
    if sample_rate < 8000:
        raise ValueError('sample_rate must be at least 8000')
    root = Path(project_root).expanduser().resolve()
    manifest_path = root / 'alignment/synctoolbox/score_annotations/score_preparation_manifest.csv'
    ready, _ = available_scores(root, manifest_path)
    out = Path(output_dir) if output_dir else root / 'alignment/synctoolbox/haydn_movement_diagnostics/full_movement_audio'
    renderings = {}
    for label, work in MOVEMENTS.items():
        if work not in ready:
            raise FileNotFoundError(f'Prepared score missing for {label} ({work})')
        score_csv = Path(ready[work]['score_csv']).resolve()
        meta_path = score_csv.with_name(score_csv.stem + '.meta.json')
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        bpm = float(Fraction(meta['bpm_nominal']))
        q0 = float(Fraction(meta['score_start_quarter_absolute']))
        q1 = float(Fraction(meta['score_end_quarter_absolute']))
        if not (math.isfinite(bpm) and bpm > 0 and q1 > q0):
            raise ValueError(f'Invalid BPM or score range in {meta_path}')
        notes = pd.read_csv(score_csv, sep=';')
        required = {'start', 'duration', 'pitch', 'velocity'}
        if not required.issubset(notes.columns) or notes.empty:
            raise ValueError(f'Missing note annotations in {score_csv}')
        duration = (q1 - q0) * 60 / bpm
        if len(notes) > 100000 or duration > 3600:
            raise ValueError('Refusing to synthesize an unexpectedly long score')
        if not np.isfinite(notes[list(required)].to_numpy(dtype=float)).all():
            raise ValueError(f'Non-finite score note information: {score_csv}')
        events = []
        for note in notes.itertuples(index=False):
            start = float(note.start)
            end = start + float(note.duration)
            pitch = int(note.pitch)
            vel = float(note.velocity)
            if start < 0 or end <= start or end > duration + 0.1 or not 0 <= pitch <= 127 or not 0 <= vel <= 127:
                raise ValueError(f'Invalid note event in {score_csv}: {note}')
            events.append((start, end, pitch, vel))
        out.mkdir(parents=True, exist_ok=True)
        wav_path = out / f'{work}_full_nominal.wav'
        render_meta_path = out / f'{work}_full_nominal.json'
        import hashlib
        source_checksum = hashlib.sha256(score_csv.read_bytes() + meta_path.read_bytes()).hexdigest()
        expected_meta = {
            'work_id': work,
            'score_annotation_csv': str(score_csv),
            'source_sha256': source_checksum,
            'nominal_bpm': bpm,
            'score_start_quarter_absolute': q0,
            'score_end_quarter_absolute': q1,
            'nominal_duration_s': duration,
            'sample_rate': sample_rate,
            'synthesizer': 'haydn_movement_review._piano_like_synth; nominal note times; no DTW',
            'status': 'synthetic_reference_for_listening_not_ground_truth',
        }
        if wav_path.exists() and not overwrite:
            if not render_meta_path.is_file() or json.loads(render_meta_path.read_text(encoding='utf8')) != expected_meta:
                raise FileExistsError(f'{wav_path} exists but source or settings changed. Use overwrite=True to regenerate.')
        else:
            # Render note intervals for the complete movement, not a DTW-selected excerpt.
            samples = _piano_like_synth(events, duration_s=duration + 0.15, sr=sample_rate)
            sf.write(wav_path, samples, sample_rate, subtype='PCM_16')
            render_meta_path.write_text(json.dumps(expected_meta, indent=2) + '\n', encoding='utf-8')
        renderings[label] = RenderedMovement(
            label=label, work_id=work, wav_path=wav_path, score_csv=score_csv,
            bpm_nominal=bpm, score_start_quarter=q0, score_end_quarter=q1,
            nominal_duration_s=duration, sample_rate=sample_rate,
        )
    return renderings


def show_full_movement_players(rendered: Mapping[str, RenderedMovement],
                               *, project_root: str | Path,
                               excerpts: Sequence[str] = ('haydn_sonata24_mv23.001.wav',
                                                          'haydn_sonata24_mv23.002.wav')):
    """Display full, seekable HTML audio players with original Jiang excerpts.

    No DTW scores or chosen passages are involved. Users can seek to arbitrary
    times and report ranges shown by the movement players.
    """
    from IPython.display import Audio, Markdown, display
    root = Path(project_root).expanduser().resolve()
    display(Markdown('### Jiang audio excerpts (original recordings)'))
    for excerpt in excerpts:
        wav = root / 'audio/wav' / excerpt
        if not wav.is_file():
            raise FileNotFoundError(wav)
        display(Markdown(f'**{excerpt}**'))
        display(Audio(filename=str(wav)))
    display(Markdown('### Full synthesized scores — independent of DTW'))
    for name in ('Movement 2', 'Movement 3'):
        r = rendered[name]
        display(Markdown(f'**Haydn {name}** — entire prepared score, nominal '
                         f'{r.bpm_nominal:g} BPM, about {r.nominal_duration_s / 60:.1f} minutes. '
                         'Seek freely; record the time shown in THIS player.'))
        display(Audio(filename=str(r.wav_path)))


def nominal_span_to_quarters(movement: RenderedMovement, start: TimeValue,
                             end: TimeValue, *, padding_s: float = 6) -> dict:
    """Convert approximate FULL-score-player time bounds to absolute score quarters.

    Padding expands the search passage; it does not change the original source
    score. The result can eventually be placed in start_q/end_q of a *copy* of
    excerpt_alignment_plan.csv, after the movement is confirmed.
    """
    lo = parse_time(start)
    hi = parse_time(end)
    if not lo < hi <= movement.nominal_duration_s + 0.25:
        raise ValueError(f'Expected 0 <= start < end <= {movement.nominal_duration_s:.1f}s')
    if padding_s < 0 or not math.isfinite(padding_s):
        raise ValueError('padding_s must be finite and nonnegative')
    lo_pad = max(0.0, lo - padding_s)
    hi_pad = min(movement.nominal_duration_s, hi + padding_s)
    start_q = movement.score_start_quarter + lo_pad * movement.bpm_nominal / 60
    end_q = movement.score_start_quarter + hi_pad * movement.bpm_nominal / 60
    start_q = max(start_q, movement.score_start_quarter)
    end_q = min(end_q, movement.score_end_quarter)
    return {
        'movement': movement.label,
        'work_id': movement.work_id,
        'heard_start_nominal_s': round(lo, 3),
        'heard_end_nominal_s': round(hi, 3),
        'padded_start_nominal_s': round(lo_pad, 3),
        'padded_end_nominal_s': round(hi_pad, 3),
        'start_q': round(start_q, 6),
        'end_q': round(end_q, 6),
        'interpretation': 'Approximate candidate score passage (unverified) for subsequent audio-to-score alignment',
    }


def write_manual_passage_plan(original_plan: str | Path, output_plan: str | Path,
                              rendered: Mapping[str, RenderedMovement],
                              decisions: Mapping[str, tuple[str, TimeValue, TimeValue]],
                              *, padding_s: float = 3.0,
                              overwrite: bool = False) -> Path:
    """Copy the original excerpt plan and fill only confirmed Haydn entries.

    decisions: excerpt filename -> ("Movement 2" or "Movement 3", start, end)
    with start/end measured in the FULL SYNTHESIZED MOVEMENT'S nominal seconds.

    The original plan is never touched. Other 47 rows are copied unchanged.
    Re-running with identical decisions is safe; changing decisions requires an
    explicit overwrite=True (and should be reviewed before using the plan).
    """
    import csv
    import io

    source = Path(original_plan).resolve()
    dest = Path(output_plan).resolve()
    if source == dest:
        raise ValueError('Refusing to overwrite original excerpt_alignment_plan.csv')
    if not decisions:
        raise ValueError('No confirmed passage choices provided')
    valid = {f'haydn_sonata24_mv23.{i:03}.wav' for i in range(3)}
    unexpected = set(decisions) - valid
    if unexpected:
        raise ValueError(f'Unexpected excerpt names: {sorted(unexpected)}')
    with source.open('r', newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        required = {'audio_file', 'work_id', 'source_score', 'score_csv',
                    'action', 'start_q', 'end_q', 'note'}
        if not required.issubset(fields):
            raise ValueError(f'Plan missing required columns: {sorted(required - set(fields))}')
        rows = list(reader)
    found = set()
    for row in rows:
        name = Path(row['audio_file']).name
        if name not in decisions:
            continue
        if row['action'] != 'review':
            raise ValueError(f'{name} has action={row["action"]!r}, expected review')
        label, start, end = decisions[name]
        if label not in rendered or label not in MOVEMENTS:
            raise ValueError(f'Unknown movement label: {label!r}')
        movement = rendered[label]
        if movement.work_id != MOVEMENTS[label]:
            raise ValueError(f'Rendered movement ID mismatch for {label}')
        interval = nominal_span_to_quarters(movement, start, end, padding_s=padding_s)
        row['work_id'] = movement.work_id
        row['score_csv'] = str(movement.score_csv.resolve())
        # The source file is the original note CSV recorded in prepare_score metadata.
        metadata_path = movement.score_csv.with_name(movement.score_csv.stem + '.meta.json')
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        row['source_score'] = (metadata.get('selection_metadata', {}).get('source_score')
                               or metadata.get('source_note_csv', ''))
        row['start_q'] = f'{interval["start_q"]:.6f}'.rstrip('0').rstrip('.')
        row['end_q'] = f'{interval["end_q"]:.6f}'.rstrip('0').rstrip('.')
        row['action'] = 'ready'
        row['note'] = (
            f'Manually identified {label} by full-score listening; approximate '
            f'nominal score time {interval["heard_start_nominal_s"]}–'
            f'{interval["heard_end_nominal_s"]}s, ±{padding_s:g}s nominal padding; '
            'quarter bounds unverified; inspect alignment after SyncToolbox'
        )
        found.add(name)
    if found != set(decisions):
        raise ValueError(f'Missing specified excerpts in original plan: {sorted(set(decisions) - found)}')
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    content = buf.getvalue().encode('utf-8')
    if dest.exists() and dest.read_bytes() != content and not overwrite:
        raise FileExistsError(f'{dest} exists with different contents; review before using overwrite=True')
    if not dest.exists() or dest.read_bytes() != content:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    return dest
