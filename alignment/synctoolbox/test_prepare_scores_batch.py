"""offline tests: python -m unittest -v test_prepare_scores_batch.py"""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from prepare_scores_batch import (
    ASAP_SELECTED_SOURCES, discover_project_root, main, prepare_all,
    read_summary, resolve_notes_csv, slug_for_file,
)

SOURCES = [
    '1st-movement-piano-concerto-op54-robert-schumann.mxl',
    '24-preludes-op28-n4-frederic-chopin.mxl',
    'Schubert — Sta\u0308ndchen, D. 957 No. 4.mxl',
    'barcarolle-opus-60-in-f-major.mxl',
    'chopin-ballade-no-1-in-g-minor-op-23.mxl',
    'debussy-fille-aux-cheveux-de-lin.mxl',
    'debussy-voiles.mxl',
    'etude-s-1413-in-g-minor-la-campanella-liszt.mxl',
    'moment-musicaux-op-94-no-2-in-a-flat-major-franz-schubert.mxl',
    'mozart_piano_concerto_17_453_1_(nc)fisher.mid',
    'rach_prelude.mxl',
    'haydn_hob_xvi_24_mv1.mid',
    'haydn_hob_xvi_24_mv23.mid',
    'sonate-no-31-1st-movement.mxl',
    'sonate-no-8pathetique-1st-movement.mxl',
]


def write_notes(path: Path, pitch: int = 60) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['pitch_midi', 'onset_quarter', 'offset_quarter',
                         'onset_whole_fraction', 'offset_whole_fraction', 'is_grace'])
        writer.writerow([pitch, '0', '1', '0', '1/4', 'False'])
        writer.writerow([pitch+1, '1', '2', '1/4', '1/2', 'False'])
        writer.writerow([pitch+2, '0', '0', '0', '0', 'True'])


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.notesdir = self.root / 'score-processing' / 'score-notes'
        self.notesdir.mkdir(parents=True)
        with (self.notesdir / 'extraction_summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer=csv.writer(f)
            writer.writerow(['source_file','variant','csv','notes'])
            for i, source in enumerate(SOURCES):
                filename=f'file_{i:02}.csv'
                # Mixed summary field formats exercise fallback resolution.
                csv_field=filename if i%2 else f'score-processing/score-notes/{filename}'
                writer.writerow([source, 'original', csv_field, '3'])
                write_notes(self.notesdir / filename, pitch=59+i)
        ad = self.notesdir / 'timing-adjusted'
        ad.mkdir()
        with (ad / 'timing_correction_summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer=csv.writer(f)
            writer.writerow(['source_file','csv'])
            for i, source in enumerate(s for s in SOURCES if s.endswith('.mid')):
                filename=f'adjusted_{i}.csv'
                writer.writerow([source,filename])
                write_notes(ad / filename, pitch=80+i)

    def tearDown(self):
        self.temp.cleanup()

    def test_batch_defaults_11_and_4_skipped(self):
        rows, manifest = prepare_all(self.root)
        self.assertEqual(len(rows),15)
        self.assertEqual(sum(r['status']=='skipped_asap' for r in rows),4)
        self.assertEqual(sum(r['status']=='prepared' for r in rows),11)
        self.assertIsNotNone(manifest)
        files = list((self.root/'alignment/synctoolbox/results/score_annotations').glob('*.meta.json'))
        self.assertEqual(len(files), 11)
        self.assertTrue(all(r['prepared_notes']=='2' for r in rows if r['status']=='prepared'))
        with manifest.open(newline="", encoding="utf-8") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 15)
        # Idempotent: no destructive rewriting on a second invocation.
        rows2,_=prepare_all(self.root)
        self.assertEqual(sum(r['status']=='already_prepared' for r in rows2),11)
        self.assertEqual(sum(r['status']=='skipped_asap' for r in rows2),4)

    def test_all_included(self):
        rows,_=prepare_all(self.root,include_asap=True,dry_run=True)
        self.assertEqual(sum(r['status']=='would_prepare' for r in rows),15)
        self.assertFalse((self.root/'alignment/synctoolbox/results/score_annotations').exists())

    def test_adjusted_midi(self):
        rows,_=prepare_all(self.root,midi_variant='timing-adjusted')
        midi=[r for r in rows if r['source_format']=='MIDI' and r['status']=='prepared']
        self.assertEqual(len(midi), 3)
        self.assertTrue(all('timing-adjusted' in r['input_note_csv'] for r in midi))
        self.assertTrue(all('__timing_adjusted' in r['annotation_csv'] for r in midi))
        with Path(midi[0]['annotation_csv']).open(newline='',encoding='utf-8') as f:
            ann=list(csv.DictReader(f,delimiter=';'))
        self.assertTrue(80 <= int(ann[0]['pitch']) <= 82)

    def test_stale_output_guard(self):
        rows,_=prepare_all(self.root)
        chosen=next(r for r in rows if r['status']=='prepared')
        path=Path(chosen['input_note_csv'])
        write_notes(path,pitch=90)
        rows2,_=prepare_all(self.root)
        self.assertTrue(any(r['status']=='ERROR' for r in rows2))
        rows3,_=prepare_all(self.root,overwrite=True)
        self.assertFalse(any(r['status']=='ERROR' for r in rows3))

    def test_sanitized_output_and_exact_skips(self):
        self.assertEqual(slug_for_file('Schubert — Sta\u0308ndchen, D. 957 No. 4.mxl'),
                         'schubert_standchen_d_957_no_4')
        self.assertEqual(len(ASAP_SELECTED_SOURCES),4)
        # A similar-looking but different piece should not be excluded.
        self.assertNotIn('sonate-no-8pathetique-1st-movement.mxl', ASAP_SELECTED_SOURCES)

    def test_cli_dry_run(self):
        import subprocess,sys
        p=Path(__file__).parent / 'prepare_scores_batch.py'
        result=subprocess.run([sys.executable,str(p),'--project-root',str(self.root),'--dry-run'],
                              capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('would_prepare=11',result.stdout)


if __name__ == '__main__':
    unittest.main()
