from __future__ import annotations

import argparse
import csv
from fractions import Fraction
from pathlib import Path
from typing import Optional, Sequence, Union

from prepare_score import Numberish, PreparedFiles, as_fraction, prepare_score


def _state_position(row: dict, prefix: str, row_number: int) -> Fraction:
    """Return absolute start/length in QUARTERS from either existing state export."""
    if prefix == 'start':
        q_field, w_field = 'start_quarter', 'score_position_whole'
    else:
        q_field, w_field = 'length_quarter', 'nominal_length_whole'
    q_value = str(row.get(q_field, '') or '').strip()
    w_value = str(row.get(w_field, '') or '').strip()
    q = as_fraction(q_value, label=q_field) if q_value else None
    w = 4 * as_fraction(w_value, label=w_field) if w_value else None
    if q is None and w is None:
        raise ValueError(f'Row {row_number}: missing {q_field} and {w_field}')
    if q is not None and w is not None and abs(float(q - w)) > 1e-3:
        raise ValueError(f'Row {row_number}: {q_field} and {w_field} disagree')
    return w if w is not None else q


def range_from_state_indices(
    states_csv: Union[str, Path], start_state: int, end_state: int
) -> tuple[Fraction, Fraction]:
    """Use inclusive state indices; output exact quarter-note start/end bounds.

    Supports source `score-states` (start_quarter/length_quarter) and final
    `symbolic-scores` (score_position_whole/nominal_length_whole) CSVs.
    """
    path = Path(states_csv)
    if not path.is_file():
        raise FileNotFoundError(f'Score-state CSV not found: {path}')
    if start_state > end_state:
        raise ValueError('start_state must be <= end_state')
    matched: dict[int, tuple[Fraction, Fraction]] = {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if 'state_index' not in (reader.fieldnames or []):
            raise ValueError(f'{path}: missing state_index column')
        for row_number, row in enumerate(reader, 2):
            try:
                index = int(row['state_index'])
            except (ValueError, TypeError) as exc:
                raise ValueError(f'Row {row_number}: invalid state_index') from exc
            if start_state <= index <= end_state:
                if index in matched:
                    raise ValueError(f'{path}: duplicate state_index {index}')
                start = _state_position(row, 'start', row_number)
                duration = _state_position(row, 'length', row_number)
                if duration <= 0:
                    raise ValueError(f'Row {row_number}: nonpositive state length')
                matched[index] = (start, start + duration)
    expected = set(range(start_state, end_state + 1))
    missing = expected - set(matched)
    if missing:
        raise ValueError(f'{path}: {len(missing)} missing states in selected range; first missing: {min(missing)}')
    positions = [matched[i] for i in range(start_state, end_state + 1)]
    for prev, current in zip(positions, positions[1:]):
        if abs(float(prev[1] - current[0])) > 1e-3:
            raise ValueError(
                f'Noncontiguous state boundaries: previous ends {prev[1]}, next starts {current[0]}'
            )
    return positions[0][0], positions[-1][1]


def prepare_excerpt(
    notes_csv: Union[str, Path], output_csv: Union[str, Path],
    *, bpm: Numberish = 120, nominal_velocity: int = 80,
    start_quarter: Optional[Numberish] = None,
    end_quarter: Optional[Numberish] = None,
    states_csv: Optional[Union[str, Path]] = None,
    start_state: Optional[int] = None,
    end_state: Optional[int] = None,
    excerpt_id: Optional[str] = None,
) -> PreparedFiles:
    """Select a specified score passage and generate SyncToolbox input.

    Exactly one selection method must be used:
      - start_quarter and end_quarter (absolute positions in the full score)
      - states_csv plus inclusive start_state and end_state

    Notes overlapping the selected interval are clipped; the corresponding
    full-score positions and clipping flags are preserved in the mapping CSV.
    """
    using_q = start_quarter is not None or end_quarter is not None
    using_state = states_csv is not None or start_state is not None or end_state is not None
    if using_q == using_state:
        raise ValueError('Specify either quarter-note bounds OR a score-state range, but not both')
    if using_q:
        if start_quarter is None or end_quarter is None:
            raise ValueError('Both start_quarter and end_quarter are required')
        start_q = as_fraction(start_quarter, label='start_quarter')
        end_q = as_fraction(end_quarter, label='end_quarter')
        selected = {'range_type': 'quarter_notes'}
    else:
        if states_csv is None or start_state is None or end_state is None:
            raise ValueError('states_csv, start_state and end_state are required together')
        start_q, end_q = range_from_state_indices(states_csv, start_state, end_state)
        selected = {
            'range_type': 'inclusive_state_indices',
            'states_csv': str(Path(states_csv).resolve()),
            'start_state': int(start_state), 'end_state': int(end_state),
        }
    if end_q <= start_q:
        raise ValueError('Selected score passage must have positive duration')
    if excerpt_id:
        selected['excerpt_id'] = str(excerpt_id)
    return prepare_score(
        notes_csv, output_csv, bpm=bpm, nominal_velocity=nominal_velocity,
        start_quarter=start_q, end_quarter=end_q, metadata_extra=selected,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--notes', type=Path, required=True, help='Existing note-level score CSV')
    p.add_argument('--output', type=Path, required=True, help='Output SyncToolbox annotation CSV')
    p.add_argument('--bpm', default='120', help='Nominal BPM (not the actual performance tempo)')
    p.add_argument('--velocity', type=int, default=80, help='Constant velocity when missing')
    p.add_argument('--excerpt-id', help='Optional Jiang excerpt filename or stable identifier')
    p.add_argument('--states', type=Path, help='Existing score state or symbolic-score CSV')
    p.add_argument('--start-state', type=int, help='Inclusive first state index')
    p.add_argument('--end-state', type=int, help='Inclusive last state index')
    p.add_argument('--start-quarter', help='Absolute start in quarter notes, e.g. 3/2')
    p.add_argument('--end-quarter', help='Absolute end in quarter notes')
    args = p.parse_args(argv)
    result = prepare_excerpt(
        args.notes, args.output, bpm=args.bpm, nominal_velocity=args.velocity,
        start_quarter=args.start_quarter, end_quarter=args.end_quarter,
        states_csv=args.states, start_state=args.start_state, end_state=args.end_state,
        excerpt_id=args.excerpt_id,
    )
    print(f'Prepared {result.note_count} notes from [{result.start_quarter}, {result.end_quarter}) quarters')
    print(f'Start-clipped notes: {result.left_clipped_count}, end-clipped notes: {result.right_clipped_count}')
    print(f'SyncToolbox CSV: {result.annotation_csv}')
    print(f'Position mapping: {result.mapping_csv}')
    print(f'Metadata: {result.metadata_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
