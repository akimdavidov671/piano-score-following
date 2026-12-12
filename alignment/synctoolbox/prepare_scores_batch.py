from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from prepare_score import prepare_score, as_fraction

SUMMARY_REL = Path('score-processing/score-notes/extraction_summary.csv')
ADJUSTED_REL = Path('score-processing/score-notes/timing-adjusted/timing_correction_summary.csv')
OUTPUT_REL = Path('alignment/synctoolbox/results/score_annotations')

# Exact source names, derived from the score inventory.
# Use a normalized comparison for diacritics/case, but never a loose substring.
ASAP_SELECTED_SOURCES = {
    'barcarolle-opus-60-in-f-major.mxl': 'Chopin Barcarolle (selected ASAP TSV)',
    'chopin-ballade-no-1-in-g-minor-op-23.mxl': 'Chopin Ballade No.1 (selected ASAP TSV)',
    'etude-s-1413-in-g-minor-la-campanella-liszt.mxl': 'Liszt La campanella (selected ASAP TSV)',
    'sonate-no-31-1st-movement.mxl': 'Beethoven Sonata No.31 movement 1 (selected ASAP TSV)',
}

MANIFEST_FIELDS = (
    'source_file', 'source_format', 'notes_variant', 'status', 'reason',
    'input_note_csv', 'annotation_csv', 'mapping_csv', 'metadata_json',
    'prepared_notes', 'grace_notes_skipped', 'bpm_nominal',
)


def normalize_name(name: str) -> str:
    s = unicodedata.normalize('NFKD', str(name)).casefold()
    return ''.join(ch for ch in s if not unicodedata.combining(ch))


ASAP_BY_NORMAL_NAME = {normalize_name(key): value for key, value in ASAP_SELECTED_SOURCES.items()}

# Preserve the Prelude filename already created in the user's previous run.
PREEXISTING_OUTPUT_STEMS = {
    normalize_name('24-preludes-op28-n4-frederic-chopin.mxl'): 'chopin_prelude',
}


def slug_for_file(source_file: str) -> str:
    """Deterministic, safe artifact stem derived from actual score filename."""
    stem = Path(source_file).stem
    normalized = normalize_name(stem)
    slug = re.sub(r'[^a-z0-9]+', '_', normalized).strip('_')
    if not slug:
        raise ValueError(f'Cannot construct safe output name from source file {source_file!r}')
    return slug


def discover_project_root(script_path: Optional[Path] = None, cwd: Optional[Path] = None) -> Path:
    roots = []
    for base in (cwd or Path.cwd(), (script_path or Path(__file__)).resolve().parent):
        roots.extend((base, *base.parents))
    for path in roots:
        if (path / SUMMARY_REL).is_file():
            return path.resolve()
    raise FileNotFoundError(
        'Cannot locate score-processing/score-notes/extraction_summary.csv. '
        'Run from PW/ or specify --project-root PW.'
    )


def read_summary(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing extraction summary: {path}')
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        cols = set(reader.fieldnames or [])
        for required in ('source_file', 'csv'):
            if required not in cols:
                raise ValueError(f'{path} missing required column {required!r}; found {sorted(cols)}')
        rows = list(reader)
    return rows


def resolve_notes_csv(root: Path, summary: Path, csv_field: str) -> Path:
    """Prefer the summary's exact CSV, then its basename in that summary's folder."""
    if not csv_field.strip():
        raise ValueError(f'Empty csv field in {summary}')
    value = Path(csv_field.strip())
    candidates = (
        value if value.is_absolute() else summary.parent / value,
        summary.parent / value.name,
        root / value,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f'Input note CSV {csv_field!r} from {summary} not found. Checked: '
        + ', '.join(str(p) for p in candidates)
    )


def is_midi(source_file: str) -> bool:
    return Path(source_file).suffix.casefold() in ('.mid', '.midi')


def variant_index(path: Path, *, only_original: bool) -> dict[str, dict[str, str]]:
    rows = read_summary(path)
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        source = row['source_file'].strip()
        if not source:
            continue
        if only_original and row.get('variant', 'original').strip().casefold() != 'original':
            continue
        key = normalize_name(source)
        if key in result:
            raise ValueError(f'Duplicate summary rows for {source!r} in {path}')
        result[key] = row
    return result


def outputs_match_source(notes: Path, output: Path, bpm: str, nominal_velocity: int) -> bool:
    """Reuse artifacts only if the inputs/configuration and all three outputs match."""
    mapping = output.with_name(output.stem + '.mapping.csv')
    metadata = output.with_name(output.stem + '.meta.json')
    if not all(p.is_file() and p.stat().st_size > 0 for p in (output, mapping, metadata)):
        return False
    try:
        info = json.loads(metadata.read_text(encoding='utf-8'))
        return (
            Path(info['source_note_csv']).resolve() == notes.resolve()
            and info['bpm_nominal'] == str(as_fraction(bpm, label='bpm'))
            and info['annotation_velocity_default'] == nominal_velocity
            and notes.stat().st_mtime_ns <= min(x.stat().st_mtime_ns for x in (output, mapping, metadata))
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def prepare_all(
    root: Path,
    *, output_dir: Optional[Path] = None,
    bpm: str = '120',
    nominal_velocity: int = 80,
    include_asap: bool = False,
    midi_variant: str = 'original',
    overwrite: bool = False,
    dry_run: bool = False,
) -> tuple[list[dict[str, str]], Path | None]:
    """Batch score preparation; returns per-score result rows and manifest path."""
    root = root.resolve()
    if midi_variant not in {'original', 'timing-adjusted'}:
        raise ValueError('midi_variant must be original or timing-adjusted')
    if as_fraction(bpm, label='bpm') <= 0:
        raise ValueError('bpm must be positive')
    if not 1 <= nominal_velocity <= 127:
        raise ValueError('nominal_velocity must be between 1 and 127')
    orig_summary = root / SUMMARY_REL
    original = variant_index(orig_summary, only_original=True)
    if not original:
        raise ValueError(f'No original score entries in {orig_summary}')
    adjusted_summary = root / ADJUSTED_REL
    adjusted = (
        variant_index(adjusted_summary, only_original=False)
        if midi_variant == 'timing-adjusted' else {}
    )
    outdir = output_dir or root / OUTPUT_REL
    if not outdir.is_absolute():
        outdir = root / outdir
    output_rows: list[dict[str, str]] = []
    stems_seen: dict[str, str] = {}
    for key in sorted(original):
        row = original[key]
        source = row['source_file'].strip()
        fmt = 'MIDI' if is_midi(source) else 'MusicXML'
        variant = 'original'
        path = orig_summary
        note_info = row
        selected_asap = ASAP_BY_NORMAL_NAME.get(key)
        result = {k: '' for k in MANIFEST_FIELDS}
        result.update({'source_file': source, 'source_format': fmt, 'bpm_nominal': bpm})
        if selected_asap and not include_asap:
            result.update(status='skipped_asap', reason=selected_asap)
            output_rows.append(result)
            print(f'[SKIP ASAP] {source}: {selected_asap}')
            continue
        if is_midi(source) and midi_variant == 'timing-adjusted':
            if key not in adjusted:
                result.update(status='ERROR', reason='No timing-adjusted note summary entry for this MIDI score')
                output_rows.append(result)
                print(f'[ERROR] {source}: {result["reason"]}', file=sys.stderr)
                continue
            note_info = adjusted[key]
            path = adjusted_summary
            variant = 'timing-adjusted'
        result['notes_variant'] = variant
        stem = PREEXISTING_OUTPUT_STEMS.get(key, slug_for_file(source)) + (
            '__timing_adjusted' if variant != 'original' else ''
        )
        if stem in stems_seen:
            result.update(status='ERROR', reason=f'Output filename collision with {stems_seen[stem]}')
            output_rows.append(result)
            print(f'[ERROR] {source}: {result["reason"]}', file=sys.stderr)
            continue
        stems_seen[stem] = source
        output = outdir / f'{stem}.csv'
        result.update(annotation_csv=str(output), mapping_csv=str(output.with_name(stem + '.mapping.csv')),
                      metadata_json=str(output.with_name(stem + '.meta.json')))
        try:
            notes = resolve_notes_csv(root, path, note_info['csv'])
            result['input_note_csv'] = str(notes)
            if outputs_match_source(notes, output, bpm, nominal_velocity) and not overwrite:
                result['status'] = 'already_prepared'
                # Load counts from existing metadata.
                info = json.loads(Path(result['metadata_json']).read_text(encoding='utf-8'))
                result['prepared_notes'] = str(info.get('number_of_annotations', ''))
                result['grace_notes_skipped'] = str(info.get('grace_notes_skipped', ''))
                print(f'[UNCHANGED] {source}')
            elif any(p.exists() for p in (output, Path(result['mapping_csv']), Path(result['metadata_json']))) and not overwrite:
                result.update(status='ERROR', reason='Outputs already exist but inputs/configuration changed or artifacts are incomplete; use --overwrite')
                print(f'[ERROR] {source}: {result["reason"]}', file=sys.stderr)
            elif dry_run:
                result.update(status='would_prepare', reason='No files written')
                print(f'[DRY RUN] {source} ({variant}) -> {output.name}')
            else:
                prepared = prepare_score(
                    notes, output, bpm=bpm, nominal_velocity=nominal_velocity,
                    metadata_extra={'source_score': source, 'score_variant': variant, 'batch_mode': True},
                )
                result.update(status='prepared', prepared_notes=str(prepared.note_count),
                              grace_notes_skipped=str(prepared.skipped_graces))
                print(f'[OK] {source}: {prepared.note_count} notes (skipped {prepared.skipped_graces} graces)')
        except (OSError, ValueError, KeyError) as exc:
            result.update(status='ERROR', reason=str(exc))
            print(f'[ERROR] {source}: {exc}', file=sys.stderr)
        output_rows.append(result)
    manifest: Path | None = None
    if not dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        manifest = outdir / 'score_preparation_manifest.csv'
        with manifest.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(output_rows)
        print(f'\nManifest: {manifest}')
    from collections import Counter
    counts = Counter(row['status'] for row in output_rows)
    print('Summary: ' + ', '.join(f'{key}={value}' for key, value in sorted(counts.items())))
    return output_rows, manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', type=Path, help='PW root containing score-processing/')
    parser.add_argument('--output-dir', type=Path, help='Optional output directory, relative to PW root')
    parser.add_argument('--bpm', default='120', help='Nominal score-reference BPM (default 120)')
    parser.add_argument('--velocity', type=int, default=80, help='Default velocity (default 80)')
    parser.add_argument('--include-asap', action='store_true', help='Include all four ASAP-selected source scores')
    parser.add_argument('--midi-variant', choices=['original', 'timing-adjusted'], default='original',
                        help='Which MIDI note exports to use (default original)')
    parser.add_argument('--overwrite', action='store_true', help='Replace existing annotations if needed')
    parser.add_argument('--dry-run', action='store_true', help='Preview decisions without writing')
    args = parser.parse_args(argv)
    try:
        root = args.project_root or discover_project_root()
        rows, _ = prepare_all(root, output_dir=args.output_dir, bpm=args.bpm,
                              nominal_velocity=args.velocity, include_asap=args.include_asap,
                              midi_variant=args.midi_variant, overwrite=args.overwrite,
                              dry_run=args.dry_run)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
    return 1 if any(row['status'] == 'ERROR' for row in rows) else 0


if __name__ == '__main__':
    raise SystemExit(main())
