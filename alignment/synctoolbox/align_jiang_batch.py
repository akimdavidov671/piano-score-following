from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

DEFAULT_EXCERPT_DIR = Path('audio/wav')
DEFAULT_SCORE_MANIFEST = Path('alignment/synctoolbox/results/score_annotations/score_preparation_manifest.csv')
DEFAULT_MANIFEST = Path('alignment/synctoolbox/results/coarse_localization/excerpt_alignment_plan.csv')
DEFAULT_OUTPUT = Path('alignment/synctoolbox/results/raw_alignments')
DEFAULT_REPORT = Path('alignment/synctoolbox/results/raw_alignments/alignment_batch_report.csv')

PLAN_COLS = ['audio_file', 'work_id', 'source_score', 'score_csv', 'action',
             'start_q', 'end_q', 'note']
REPORT_COLS = ['audio_file', 'work_id', 'status', 'qc', 'coarse_audio_coverage',
               'fine_audio_coverage', 'onset_coverage', 'selected_start_q',
               'selected_end_q', 'result_dir', 'score_csv', 'note', 'timestamp_utc']

# 15 source scores; Haydn movements II and III share one symbolic file.
# Full-source name matching is separate from the audio filename rules below.
SCORE_SOURCE_PATTERNS = (
    ('mozart_concerto17_m1', r'mozart.*(?:concerto|453)'),
    ('schumann_concerto_m1', r'schumann.*concerto|concerto.*schumann'),
    ('chopin_barcarolle', r'barcarolle'),
    ('chopin_prelude28_4', r'24_preludes_op28_n4|chopin.*(?:op28.*n4|prelude.*28.*4)'),
    ('chopin_ballade1', r'chopin.*ballad'),
    ('liszt_campanella', r'campanella'),
    ('rachmaninoff_prelude3_2', r'rach.*prelude'),
    ('schubert_moments780_2', r'moment.*musicau'),
    ('schubert_standchen', r'standchen'),
    ('debussy_voiles', r'debussy.*voiles'),
    ('debussy_fille', r'fille.*cheveux.*lin'),
    ('beethoven_sonata8', r'sonate_no_8pathetique|sonata_no_8|sonate_no_8'),
    ('beethoven_sonata31', r'sonate_no_31|sonata_no_31'),
    ('haydn_sonata24_m1', r'^haydn_hob_xvi_24_mv1_mid$'),
    ('haydn_sonata24_m23', r'^haydn_hob_xvi_24_mv23_mid$'),
)

# For ambiguous names we decline to guess. A filename can contain a work
# alias with an arbitrary performance number, e.g. Chopinop28no4.000.wav.
AUDIO_PATTERNS = (
    ('mozart_concerto17_m1', r'mozart.*(?:concerto|453|17)'),
    ('schumann_concerto_m1', r'schumann.*(?:concerto|op54)'),
    ('chopin_barcarolle', r'barcaroll'),
    ('chopin_prelude28_4', r'(?:chopin.*(?:op_?28.*(?:n|no|number)?_?4|prelude)|op_?28.*(?:n|no)_?4)'),
    ('chopin_ballade1', r'ballad'),
    ('liszt_campanella', r'campanella'),
    ('rachmaninoff_prelude3_2', r'rach'),
    ('schubert_moments780_2', r'moment|musicaux'),
    ('schubert_standchen', r'standchen'),
    ('debussy_voiles', r'voiles'),
    ('debussy_fille', r'fille|cheveux'),
    ('beethoven_sonata8', r'pathet|beethov.*(?:sonata|sonate).*0?8(?:_|$)'),
    ('beethoven_sonata31', r'beethov.*(?:31|110)|sonat(?:e|a).*31(?:_|$)'),
    ('haydn_sonata24_m1', r'haydn.*(?:sonata|sonate).*24.*(?:mv|mvt|movement|mov|_)(?:_)?1(?:_|$)'),
    ('haydn_sonata24_m23', r'haydn.*(?:sonata|sonate).*24.*(?:mv|mvt|movement|mov|_)(?:_)?(?:23|2_3|2|3)(?:_|$)'),
)


def normalized(value: str) -> str:
    ascii_text = unicodedata.normalize('NFKD', str(value))
    ascii_text = ''.join(c for c in ascii_text if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', '_', ascii_text.casefold()).strip('_')


def find_source_work(source_file: str) -> list[str]:
    n = normalized(Path(source_file).name)
    return [work for work, pattern in SCORE_SOURCE_PATTERNS if re.search(pattern, n)]


def find_audio_work(audio_file: str) -> list[str]:
    n = normalized(Path(audio_file).stem)
    return [work for work, pattern in AUDIO_PATTERNS if re.search(pattern, n)]


def _read_csv(path: Path, fields: set[str]) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        missing = fields - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path} missing columns: {sorted(missing)}')
        return list(reader)


def _path_from_manifest(path: str, root: Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def available_scores(root: Path, score_manifest: Path) -> tuple[dict[str, dict], dict[str, str]]:
    rows = _read_csv(score_manifest, {'source_file', 'status', 'annotation_csv'})
    ready: dict[str, dict] = {}
    excluded: dict[str, str] = {}
    for row in rows:
        matches = find_source_work(row['source_file'])
        if len(matches) != 1:
            raise ValueError(f'Cannot uniquely categorize source score {row["source_file"]!r}: {matches}')
        work_id = matches[0]
        if work_id in ready or work_id in excluded:
            raise ValueError(f'Duplicate source scores for {work_id} in {score_manifest}')
        if row['status'] in {'prepared', 'already_prepared'}:
            score_path = _path_from_manifest(row['annotation_csv'], root)
            if not score_path.is_file() or not score_path.with_name(score_path.stem + '.meta.json').is_file():
                raise FileNotFoundError(f'Prepared annotation or metadata missing for {work_id}: {score_path}')
            ready[work_id] = {'source_file': row['source_file'], 'score_csv': score_path}
        else:
            excluded[work_id] = f'Score preparation status={row["status"]}: {row.get("reason", "")}'
    return ready, excluded


def init_plan(root: Path, *, audio_dir: Path, score_manifest: Path, plan_path: Path,
              overwrite: bool = False) -> list[dict[str, str]]:
    if plan_path.exists() and not overwrite:
        raise FileExistsError(f'{plan_path} already exists. Edit it directly, or use --overwrite-plan to recreate it.')
    ready, unavailable = available_scores(root, score_manifest)
    audio_files = sorted(audio_dir.glob('*.wav'))
    if not audio_files:
        raise FileNotFoundError(f'No WAV excerpts found at {audio_dir}')
    rows = []
    for audio in audio_files:
        matches = find_audio_work(audio.name)
        row = dict.fromkeys(PLAN_COLS, '')
        row['audio_file'] = str(audio.resolve())
        if len(matches) != 1:
            row['action'] = 'review'
            row['note'] = f'Filename work mapping {matches if matches else "not found"}; set work_id and score_csv manually'
        else:
            work = matches[0]
            row['work_id'] = work
            if work in ready:
                row['source_score'] = ready[work]['source_file']
                row['score_csv'] = str(ready[work]['score_csv'])
                row['action'] = 'ready'
                row['note'] = 'Filename-based assignment; inspect before running'
            else:
                row['action'] = 'skip_missing_score'
                row['note'] = unavailable.get(work, f'No prepared score annotation for {work}')
        rows.append(row)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(plan_path, PLAN_COLS, rows)
    return rows


def _write_csv(path: Path, cols: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, cols, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _validate_plan_row(row: dict[str, str], root: Path) -> tuple[Path, Path, Optional[float], Optional[float]]:
    audio = _path_from_manifest(row['audio_file'], root)
    score = _path_from_manifest(row['score_csv'], root)
    if not audio.is_file():
        raise FileNotFoundError(f'Audio WAV missing: {audio}')
    if audio.suffix.lower() != '.wav':
        raise ValueError(f'Audio path must be a WAV: {audio}')
    if not score.is_file() or not score.with_name(score.stem + '.meta.json').is_file():
        raise FileNotFoundError(f'Score annotation or metadata missing: {score}')
    values = (row['start_q'].strip(), row['end_q'].strip())
    if bool(values[0]) != bool(values[1]):
        raise ValueError('Provide BOTH start_q and end_q, or leave both empty')
    start = float(values[0]) if values[0] else None
    end = float(values[1]) if values[1] else None
    return audio, score, start, end


def _task_identity(audio: Path, score: Path, start_q: Optional[float], end_q: Optional[float]) -> dict:
    return {
        'audio_path': str(audio), 'score_path': str(score),
        'audio_mtime_ns': audio.stat().st_mtime_ns, 'score_mtime_ns': score.stat().st_mtime_ns,
        'audio_size': audio.stat().st_size, 'score_size': score.stat().st_size,
        'start_q': start_q, 'end_q': end_q,
        'method': 'existing_run_sync_alignment_py_default_chroma_mrmsdtw',
    }


def _qc(result) -> dict:
    rate = result.feature_rate
    path = result.path
    full = max(1e-8, float(result.audio_duration_s))
    fine = float((path[0, -1] - path[0, 0]) / rate / full)
    coarse = None
    if result.coarse_path is not None:
        coarse = float((result.coarse_path[-1, 0] - result.coarse_path[0, 0])
                       / result.settings['coarse_rate_hz'] / full)
    est = result.note_estimates['estimated_performance_onset_s']
    onset_fraction = float(est.notna().mean()) if len(est) else 0.0
    # The current subsequence search may cover much less than the full audio.
    # Flag that defect rather than reporting a smooth refined path as verified.
    issues = []
    if coarse is not None and coarse < 0.90:
        issues.append('coarse locator covers less than 90% of Jiang audio')
    if fine < 0.90:
        issues.append('refined alignment covers less than 90% of Jiang audio')
    if onset_fraction < 0.90:
        issues.append('under 90% of score notes have onset estimates')
    return {
        'qc': 'review_required' if issues else 'provisional_unverified',
        'coarse_audio_coverage': '' if coarse is None else f'{coarse:.4f}',
        'fine_audio_coverage': f'{fine:.4f}',
        'onset_coverage': f'{onset_fraction:.4f}',
        'note': '; '.join(issues) if issues else 'No basic coverage warnings; musical correctness not verified',
    }


def execute_plan(root: Path, plan: Path, outdir: Path, *, only: str = '',
                 overwrite: bool = False, run: bool = False,
                 runner: Optional[Callable] = None,
                 make_diagnostics: bool = True) -> list[dict[str, str]]:
    plan_rows = _read_csv(plan, set(PLAN_COLS))
    records = []
    seen_targets = set()
    for row in plan_rows:
        name = Path(row['audio_file']).name
        if only and only.casefold() not in name.casefold():
            continue
        record = dict.fromkeys(REPORT_COLS, '')
        record.update(audio_file=row['audio_file'], work_id=row['work_id'], score_csv=row['score_csv'],
                      timestamp_utc=datetime.now(timezone.utc).isoformat())
        action = row['action'].strip()
        if action != 'ready':
            record.update(status=action or 'review', note=row['note'])
            records.append(record)
            continue
        try:
            if not row['work_id'].strip() or not re.fullmatch(r'[a-z0-9_]+', row['work_id']):
                raise ValueError('work_id must be a non-empty lowercase snake_case name')
            audio, score, start, end = _validate_plan_row(row, root)
            # Avoid collisions between different audio paths that share a filename.
            target = outdir / row['work_id'] / audio.stem
            if target in seen_targets:
                raise ValueError(f'Output directory collision: {target}')
            seen_targets.add(target)
            record['result_dir'] = str(target)
            identity = _task_identity(audio, score, start, end)
            marker = target / '.batch_completed.json'
            if marker.exists() and not overwrite:
                existing = json.loads(marker.read_text(encoding='utf-8'))
                expected = [
                    target / f'{audio.stem}.warping_path.npy',
                    target / f'{audio.stem}.warping_path.csv',
                    target / f'{audio.stem}.note_onset_estimates.csv',
                    target / f'{audio.stem}.settings.json',
                ]
                if existing.get('task') == identity and all(p.is_file() and p.stat().st_size > 0 for p in expected):
                    record.update(status='already_done', qc=existing['qc']['qc'],
                                  coarse_audio_coverage=existing['qc']['coarse_audio_coverage'],
                                  fine_audio_coverage=existing['qc']['fine_audio_coverage'],
                                  onset_coverage=existing['qc']['onset_coverage'],
                                  selected_start_q=str(existing['selected_quarters'][0]),
                                  selected_end_q=str(existing['selected_quarters'][1]),
                                  note=existing['qc']['note'])
                    records.append(record)
                    print(f'[UNCHANGED] {name}')
                    continue
                raise ValueError('Existing batch output changed or incomplete; use --overwrite to rerun')
            if target.exists() and any(target.iterdir()) and not overwrite:
                raise ValueError('Output directory already contains files without a valid matching completion marker; use --overwrite')
            if not run:
                record.update(status='would_align', note=row['note'] or 'Ready')
                records.append(record)
                print(f'[PLAN] {name} -> {score.name}' + (f' [{start}, {end}) quarters' if start is not None else ' [auto locate]'))
                continue
            # Do not keep a stale success marker if an overwrite is interrupted.
            if overwrite and marker.is_file():
                marker.unlink()
            # Delay imports until actual execution, so manifest generation and
            # --dry-run work without loading large scientific dependencies.
            if runner is None:
                from run_sync_alignment import AlignmentConfig, run_alignment, plot_alignment, plot_localization
                import matplotlib.pyplot as plt
                cfg = AlignmentConfig(start_q=start, end_q=end)
                result = run_alignment(score, audio, target, cfg)
            else:
                result = runner(score, audio, target, start_q=start, end_q=end)
            if make_diagnostics and runner is None:
                fig = plot_alignment(result)
                plt.close(fig)
                extra_fig = plot_localization(result)
                if extra_fig is not None:
                    plt.close(extra_fig)
            qc = _qc(result)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({
                'task': identity, 'qc': qc,
                'selected_quarters': list(result.selected_quarters),
            }, indent=2) + '\n', encoding='utf-8')
            record.update(status='completed_unverified', **qc,
                          selected_start_q=str(result.selected_quarters[0]),
                          selected_end_q=str(result.selected_quarters[1]))
            print(f'[DONE] {name}: {qc["qc"]}, score quarters {result.selected_quarters}')
        except (Exception) as exc:
            # A batch failure should not prevent later excerpts from running.
            record.update(status='ERROR', note=f'{type(exc).__name__}: {exc}')
            print(f'[ERROR] {name}: {exc}', file=sys.stderr)
        records.append(record)
    if only and not records:
        raise ValueError(f'No excerpt filename contains {only!r}; inspect the plan CSV')
    return records


def update_report(path: Path, new_rows: list[dict[str, str]]) -> int:
    """Preserve results from previous --only runs when updating the report."""
    previous = _read_csv(path, {'audio_file', 'status'}) if path.is_file() else []
    combined = {row['audio_file']: row for row in previous}
    for row in new_rows:
        combined[row['audio_file']] = row
    _write_csv(path, REPORT_COLS, [combined[k] for k in sorted(combined)])
    return len(combined)


def discover_root(script: Path = Path(__file__), cwd: Optional[Path] = None) -> Path:
    for base in (cwd or Path.cwd(), script.resolve().parent):
        for p in (base, *base.parents):
            if (p / 'audio' / 'wav').is_dir() and (p / DEFAULT_SCORE_MANIFEST).is_file():
                return p.resolve()
    raise FileNotFoundError('Cannot find PW project root (expected audio/wav and score preparation manifest)')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-root', type=Path, help='PW project root (auto-detected by default)')
    p.add_argument('--plan', type=Path, help='Excerpt-score mapping CSV')
    p.add_argument('--output-dir', type=Path, help='Output directory for per-excerpt results')
    p.add_argument('--report', type=Path, help='Run report CSV')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--init', action='store_true', help='Create an editable excerpt->score plan')
    mode.add_argument('--dry-run', action='store_true', help='Inspect the plan and eligible excerpts; no alignments')
    mode.add_argument('--run', action='store_true', help='Run eligible excerpts sequentially')
    p.add_argument('--only', default='', help='Filter by excerpt filename (substring)')
    p.add_argument('--overwrite-plan', action='store_true', help='Recreate plan, discarding manual mappings')
    p.add_argument('--overwrite', action='store_true', help='Rerun existing alignment result folders')
    args = p.parse_args(argv)
    try:
        root = (args.project_root or discover_root()).resolve()
        plan = args.plan or root / DEFAULT_MANIFEST
        outdir = args.output_dir or root / DEFAULT_OUTPUT
        report = args.report or root / DEFAULT_REPORT
        if args.init:
            rows = init_plan(root, audio_dir=root / DEFAULT_EXCERPT_DIR,
                             score_manifest=root / DEFAULT_SCORE_MANIFEST,
                             plan_path=plan, overwrite=args.overwrite_plan)
            print(f'Created {plan} with {len(rows)} audio excerpt(s).')
            print('Statuses:', dict(Counter(r['action'] for r in rows)))
            print('REVIEW filename-to-score assignments before --run. The first automatic score localization is unverified.')
            if len(rows) != 50:
                print(f'WARNING: Expected 50 Jiang excerpts, but found {len(rows)} WAVs at {root / DEFAULT_EXCERPT_DIR}')
            return 0
        if not plan.is_file():
            raise FileNotFoundError(f'{plan} does not exist: start with --init')
        records = execute_plan(root, plan, outdir, only=args.only, overwrite=args.overwrite, run=args.run)
        if args.run:
            report_size = update_report(report, records)
            print(f'Run report: {report} ({report_size} cumulative excerpt rows)')
        print('Summary:', dict(Counter(r['status'] for r in records)))
        return 1 if any(r['status'] == 'ERROR' for r in records) else 0
    except (OSError, ValueError) as exc:
        p.exit(1, f'ERROR: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
