from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional, Sequence, Union

Numberish = Union[str, int, float, Fraction]


@dataclass(frozen=True)
class ScoreNote:
    """One ordinary score note in original absolute quarter-note coordinates."""

    source_row: int
    pitch: int
    onset_q: Fraction
    offset_q: Fraction
    source_note_id: str = ""
    part_index: str = ""
    source_velocity: Optional[int] = None


@dataclass(frozen=True)
class PreparedFiles:
    annotation_csv: Path
    mapping_csv: Path
    metadata_json: Path
    note_count: int
    skipped_graces: int
    left_clipped_count: int
    right_clipped_count: int
    start_quarter: Fraction
    end_quarter: Fraction
    bpm: Fraction


def as_fraction(value: Numberish, *, label: str = 'number') -> Fraction:
    """Accept e.g. '3/16', '1.5', or 2; retain exact rational score times."""
    if value is None or str(value).strip().lower() in {'', 'nan', 'none', 'null'}:
        raise ValueError(f'{label} must be a non-empty number')
    try:
        result = Fraction(str(value).strip())
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise ValueError(f'Invalid {label}: {value!r}') from exc
    return result


def bool_field(value: str, *, row: int) -> bool:
    normalized = str(value).strip().lower()
    if normalized in ('', 'false', '0', 'no', 'n', 'none', 'nan'):
        return False
    if normalized in ('true', '1', 'yes', 'y'):
        return True
    raise ValueError(f'Row {row}: unrecognized is_grace value {value!r}')


def _position(row: dict, stem: str, row_number: int) -> Fraction:
    """Prefer preserved whole-note fractions to rounded quarter-note floats."""
    fraction_name = f'{stem}_whole_fraction'
    quarter_name = f'{stem}_quarter'
    fraction_value = str(row.get(fraction_name, '') or '').strip()
    quarter_value = str(row.get(quarter_name, '') or '').strip()
    precise = None
    if fraction_value and fraction_value.lower() not in {'nan', 'none'}:
        precise = 4 * as_fraction(fraction_value, label=f'{fraction_name} at row {row_number}')
    rough = None
    if quarter_value and quarter_value.lower() not in {'nan', 'none'}:
        rough = as_fraction(quarter_value, label=f'{quarter_name} at row {row_number}')
    if precise is not None and rough is not None and abs(float(precise - rough)) > 1e-3:
        raise ValueError(
            f'Row {row_number}: {fraction_name} ({precise} quarter notes) disagrees '
            f'with {quarter_name} ({rough})'
        )
    if precise is not None:
        return precise
    if rough is not None:
        return rough
    raise ValueError(
        f'Row {row_number}: missing both {fraction_name} and {quarter_name}'
    )


def read_score_notes(input_csv: Union[str, Path]) -> tuple[list[ScoreNote], dict]:
    """Read and validate the notebook's note-level CSV (no source re-parsing)."""
    path = Path(input_csv)
    if not path.is_file():
        raise FileNotFoundError(f'Note-level CSV not found: {path}')
    notes: list[ScoreNote] = []
    stats = {'source_rows': 0, 'grace_notes_skipped': 0}
    with path.open('r', newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        cols = set(reader.fieldnames or [])
        if 'pitch_midi' not in cols:
            raise ValueError(f'{path} is not a note-level CSV: expected pitch_midi; found {sorted(cols)}')
        for name in ('onset', 'offset'):
            if not {f'{name}_quarter', f'{name}_whole_fraction'} & cols:
                raise ValueError(f'{path}: expected {name}_quarter or {name}_whole_fraction')
        for row_number, row in enumerate(reader, 2):
            stats['source_rows'] += 1
            if bool_field(row.get('is_grace', ''), row=row_number):
                stats['grace_notes_skipped'] += 1
                continue
            try:
                pitch = int(str(row['pitch_midi']).strip())
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Row {row_number}: invalid MIDI pitch {row.get("pitch_midi")!r}') from exc
            if not 0 <= pitch <= 127:
                raise ValueError(f'Row {row_number}: MIDI pitch out of range: {pitch}')
            start = _position(row, 'onset', row_number)
            end = _position(row, 'offset', row_number)
            if end <= start:
                raise ValueError(f'Row {row_number}: nonpositive note duration ({start} to {end} quarters)')
            v = None
            v_field = str(row.get('velocity', '') or '').strip()
            if v_field and v_field.lower() not in {'nan', 'none'}:
                try:
                    v = int(v_field)
                except ValueError as exc:
                    raise ValueError(f'Row {row_number}: invalid velocity {v_field!r}') from exc
                if not 1 <= v <= 127:
                    raise ValueError(f'Row {row_number}: velocity must be in [1,127]')
            notes.append(ScoreNote(
                source_row=row_number, pitch=pitch, onset_q=start, offset_q=end,
                source_note_id=str(row.get('note_id', '') or '').strip(),
                part_index=str(row.get('part_index', '') or '').strip(),
                source_velocity=v,
            ))
    if not notes:
        raise ValueError(f'No ordinary notes found in {path}')
    notes.sort(key=lambda n: (n.onset_q, n.pitch, n.part_index, n.source_row))
    return notes, stats


def _float_s(number: Fraction) -> str:
    return f'{float(number):.9f}'


def _write_csv(path: Path, header: Sequence[str], rows: list[dict], delimiter: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=header, delimiter=delimiter, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def prepare_score(
    notes_csv: Union[str, Path], output_csv: Union[str, Path],
    *, bpm: Numberish = 120, nominal_velocity: int = 80,
    start_quarter: Numberish = 0, end_quarter: Optional[Numberish] = None,
    metadata_extra: Optional[dict] = None,
) -> PreparedFiles:
    """Create SyncToolbox CSV and a lossless-position mapping for a score passage.

    Time is relative to `start_quarter`: quarter-note 0 in a selected passage
    becomes nominal time 0. A note crossing a passage boundary is clipped to
    that boundary and flagged in the mapping. Clipped left notes get an
    artificial attack at t=0 for feature generation; review this if critical.

    If end_quarter is omitted, the final ordinary note's offset is used.
    No alignment to a performance is computed.
    """
    path = Path(notes_csv)
    out = Path(output_csv)
    if path.resolve() == out.resolve():
        raise ValueError('Output CSV must differ from the source note CSV')
    if not 1 <= nominal_velocity <= 127:
        raise ValueError('nominal_velocity must be from 1 through 127')
    bpm_fraction = as_fraction(bpm, label='bpm')
    if bpm_fraction <= 0 or not math.isfinite(float(bpm_fraction)):
        raise ValueError('bpm must be positive and finite')
    start = as_fraction(start_quarter, label='start_quarter')
    notes, source_stats = read_score_notes(path)
    end = max(n.offset_q for n in notes) if end_quarter is None else as_fraction(end_quarter, label='end_quarter')
    if end <= start:
        raise ValueError('end_quarter must be greater than start_quarter')
    # Nominal seconds per quarter note (not tied to actual recording tempo).
    seconds_per_quarter = Fraction(60, 1) / bpm_fraction
    annotation: list[dict] = []
    mapping: list[dict] = []
    clipped_left = clipped_right = 0
    for n in notes:
        if n.offset_q <= start or n.onset_q >= end:
            continue
        clipped_start = n.onset_q < start
        clipped_end = n.offset_q > end
        clipped_left += int(clipped_start)
        clipped_right += int(clipped_end)
        local_onset = max(n.onset_q, start) - start
        local_offset = min(n.offset_q, end) - start
        start_s = local_onset * seconds_per_quarter
        duration_s = (local_offset - local_onset) * seconds_per_quarter
        if duration_s <= 0:
            raise AssertionError('Clipping produced a nonpositive duration')
        velocity = nominal_velocity
        ann = {
            'start': _float_s(start_s), 'duration': _float_s(duration_s),
            'pitch': str(n.pitch), 'velocity': str(velocity),
        }
        annotation.append(ann)
        mapping.append({
            'annotation_row': str(len(annotation)),
            'source_csv_row': str(n.source_row),
            'source_note_id': n.source_note_id, 'part_index': n.part_index,
            'pitch_midi': str(n.pitch), 'velocity': str(velocity),
            'original_onset_quarter': str(n.onset_q),
            'original_offset_quarter': str(n.offset_q),
            'local_onset_quarter': str(local_onset),
            'local_offset_quarter': str(local_offset),
            'clipped_at_start': str(clipped_start).lower(),
            'clipped_at_end': str(clipped_end).lower(),
            **ann,
        })
    if not annotation:
        raise ValueError(f'No notes overlap score interval [{start}, {end}) quarters')
    mapping_path = out.with_name(out.stem + '.mapping.csv')
    metadata_path = out.with_name(out.stem + '.meta.json')
    for artifact in (mapping_path, metadata_path):
        if artifact.resolve() == path.resolve() or artifact.resolve() == out.resolve():
            raise ValueError(f'Conflicting output path: {artifact}')
    _write_csv(out, ['start', 'duration', 'pitch', 'velocity'], annotation, delimiter=';')
    mapping_fields = [
        'annotation_row', 'source_csv_row', 'source_note_id', 'part_index',
        'pitch_midi', 'velocity', 'original_onset_quarter', 'original_offset_quarter',
        'local_onset_quarter', 'local_offset_quarter', 'clipped_at_start',
        'clipped_at_end', 'start', 'duration', 'pitch',
    ]
    _write_csv(mapping_path, mapping_fields, mapping, delimiter=',')
    metadata = {
        'source_note_csv': str(path.resolve()),
        'annotation_csv': str(out.resolve()),
        'mapping_csv': str(mapping_path.resolve()),
        'bpm_nominal': str(bpm_fraction),
        'seconds_per_quarter_nominal': str(seconds_per_quarter),
        'score_start_quarter_absolute': str(start),
        'score_end_quarter_absolute': str(end),
        'selection_interval': '[start,end)',
        'annotation_columns': ['start', 'duration', 'pitch', 'velocity'],
        'annotation_delimiter': ';',
        'annotation_time_unit': 'nominal_seconds_relative_to_selected_score_start',
        'annotation_velocity_default': nominal_velocity,
        'annotation_velocity_policy': 'uniform',
        'number_of_annotations': len(annotation),
        'original_source_rows': source_stats['source_rows'],
        'grace_notes_skipped': source_stats['grace_notes_skipped'],
        'notes_clipped_at_start': clipped_left,
        'notes_clipped_at_end': clipped_right,
        'note': ('The nominal BPM is not the pianist\'s observed tempo. '
                 'Left-clipped sustained notes generate an artificial attack at t=0.'),
    }
    if metadata_extra:
        metadata['selection_metadata'] = metadata_extra
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return PreparedFiles(
        annotation_csv=out, mapping_csv=mapping_path,
        metadata_json=metadata_path, note_count=len(annotation),
        skipped_graces=source_stats['grace_notes_skipped'],
        left_clipped_count=clipped_left, right_clipped_count=clipped_right,
        start_quarter=start, end_quarter=end, bpm=bpm_fraction,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--notes', type=Path, required=True, help='Existing note-level CSV from score-processing/score-notes')
    parser.add_argument('--output', type=Path, required=True, help='SyncToolbox semicolon-delimited annotation CSV')
    parser.add_argument('--bpm', default='120', help='Nominal tempo, quarter-note beats per minute (default 120)')
    parser.add_argument('--velocity', type=int, default=80, help='Constant velocity when score has none (default 80)')
    args = parser.parse_args(argv)
    result = prepare_score(args.notes, args.output, bpm=args.bpm, nominal_velocity=args.velocity)
    print(f'Prepared {result.note_count} notes (skipped {result.skipped_graces} grace notes)')
    print(f'SyncToolbox CSV: {result.annotation_csv}')
    print(f'Position mapping: {result.mapping_csv}')
    print(f'Metadata: {result.metadata_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
