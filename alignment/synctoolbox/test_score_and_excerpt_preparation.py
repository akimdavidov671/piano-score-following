import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from prepare_score import prepare_score, read_score_notes
from prepare_excerpt import prepare_excerpt, range_from_state_indices


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.notes = self.dir / 'notes.csv'
        self.states = self.dir / 'states.csv'
        # Score note table from the columns documented in score-processing.ipynb.
        with self.notes.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['pitch_midi','onset_quarter','offset_quarter',
                        'onset_whole_fraction','offset_whole_fraction','is_grace',
                        'part_index','note_id'])
            w.writerows([
                [60,'0.0000','1.0000','0','1/4','False','0','c4'],
                [64,'0.5000','2.0000','1/8','1/2','False','0','e4'],
                [67,'1.2500','1.2500','5/16','5/16','True','0','grace'],
                [67,'1.5000','2.5000','3/8','5/8','False','1','g4'],
                [72,'2.5000','3.5000','5/8','7/8','False','1','c5'],
            ])
        with self.states.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['state_index','score_position_whole','nominal_length_whole'])
            w.writerows([[1,'0','1/8'],[2,'1/8','1/8'],[3,'1/4','1/8'],
                         [4,'3/8','1/8'],[5,'1/2','1/8'],[6,'5/8','1/4']])

    def tearDown(self):
        self.tmp.cleanup()

    def _read_ann(self, path):
        with path.open(newline='') as f:
            return list(csv.DictReader(f, delimiter=';'))

    def _read_map(self, path):
        with path.open(newline='') as f:
            return list(csv.DictReader(f))

    def test_full_score_and_grace_exclusion(self):
        result = prepare_score(self.notes, self.dir/'score.csv', bpm=120)
        ann = self._read_ann(result.annotation_csv)
        mapping = self._read_map(result.mapping_csv)
        self.assertEqual(len(ann), 4)
        self.assertEqual(list(ann[0]), ['start','duration','pitch','velocity'])
        self.assertEqual(ann[0], {'start':'0.000000000','duration':'0.500000000','pitch':'60','velocity':'80'})
        self.assertEqual(ann[1]['start'], '0.250000000')
        self.assertEqual(mapping[1]['original_onset_quarter'], '1/2')
        self.assertEqual(mapping[1]['original_offset_quarter'], '2')
        self.assertEqual(result.skipped_graces, 1)
        self.assertEqual(result.bpm, 120)
        meta = json.loads(result.metadata_json.read_text())
        self.assertEqual(meta['score_start_quarter_absolute'], '0')
        self.assertEqual(meta['grace_notes_skipped'], 1)
        self.assertTrue(self.notes.is_file())

    def test_explicit_excerpt_range_with_crossing_notes(self):
        result = prepare_excerpt(self.notes, self.dir/'excerpt.csv',
                                 start_quarter='3/4', end_quarter='9/4', bpm=90,
                                 excerpt_id='my_excerpt.000.wav')
        ann = self._read_ann(result.annotation_csv)
        mapping = self._read_map(result.mapping_csv)
        self.assertEqual(len(ann), 3)  # all except grace and note starting at 2.5
        self.assertEqual(result.left_clipped_count, 2)
        self.assertEqual(result.right_clipped_count, 1)
        self.assertEqual(ann[0]['start'], '0.000000000')
        self.assertEqual(ann[0]['duration'], '0.166666667')  # note ends quarter 1
        self.assertEqual(ann[1]['duration'], '0.833333333')  # 1.25 quarters
        self.assertEqual(ann[2]['start'], '0.500000000')
        self.assertEqual(mapping[0]['clipped_at_start'], 'true')
        self.assertEqual(mapping[1]['clipped_at_end'], 'false') # note 64 ends at 2 < 2.25
        self.assertEqual(mapping[2]['clipped_at_end'], 'true')
        meta = json.loads(result.metadata_json.read_text())
        self.assertEqual(meta['selection_metadata']['excerpt_id'], 'my_excerpt.000.wav')

    def test_states_range_and_exact_positions(self):
        start, end = range_from_state_indices(self.states, 2, 4)
        self.assertEqual(str(start), '1/2')
        self.assertEqual(str(end), '2')
        result = prepare_excerpt(self.notes, self.dir/'from_states.csv',
                                 states_csv=self.states, start_state=2, end_state=4)
        self.assertEqual(result.start_quarter, start)
        self.assertEqual(result.end_quarter, end)
        meta = json.loads(result.metadata_json.read_text())
        self.assertEqual(meta['selection_metadata']['range_type'], 'inclusive_state_indices')
        self.assertEqual(meta['selection_metadata']['start_state'], 2)

    def test_score_states_quarter_columns(self):
        path = self.dir/'quarter_states.csv'
        with path.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['state_index','start_quarter','length_quarter'])
            w.writerows([[1,'1.0','0.5'],[2,'1.5','0.5']])
        self.assertEqual(tuple(map(str,range_from_state_indices(path,1,2))),('1','2'))

    def test_missing_state_raises(self):
        with self.assertRaisesRegex(ValueError, 'missing states'):
            range_from_state_indices(self.states, 1, 7)

    def test_invalid_quarter_range_and_selection(self):
        with self.assertRaises(ValueError):
            prepare_excerpt(self.notes, self.dir/'x.csv', start_quarter=4,end_quarter=5)
        with self.assertRaisesRegex(ValueError, 'either quarter-note'):
            prepare_excerpt(self.notes, self.dir/'x.csv')
        with self.assertRaisesRegex(ValueError, 'both'):
            prepare_excerpt(self.notes, self.dir/'x.csv', start_quarter=1,end_quarter=2,
                            states_csv=self.states,start_state=1,end_state=2)

    def test_bad_score_fails_loudly(self):
        path=self.dir/'bad.csv'
        path.write_text('pitch_midi,onset_quarter,offset_quarter,is_grace\n60,2,1,False\n')
        with self.assertRaisesRegex(ValueError,'nonpositive note duration'):
            read_score_notes(path)

    def test_fraction_column_precision_conflict_raises(self):
        path=self.dir/'mismatched.csv'
        path.write_text('pitch_midi,onset_quarter,offset_quarter,onset_whole_fraction,offset_whole_fraction,is_grace\n60,1,2,1/2,1,False\n')
        with self.assertRaisesRegex(ValueError,'disagrees'):
            read_score_notes(path)

    def test_prepared_score_default_velocity(self):
        result=prepare_score(self.notes, self.dir/'score_other.csv', bpm=88,nominal_velocity=63)
        self.assertTrue(all(x['velocity']=='63' for x in self._read_ann(result.annotation_csv)))

    def test_cli_end_to_end(self):
        p=Path(__file__).parent
        output=self.dir/'cli.csv'
        run=subprocess.run([sys.executable,str(p/'prepare_excerpt.py'),'--notes',str(self.notes),
                            '--states',str(self.states),'--start-state','1','--end-state','3',
                            '--output',str(output)],capture_output=True,text=True)
        self.assertEqual(run.returncode,0,run.stderr)
        self.assertTrue(output.exists())
        self.assertIn('Position mapping:',run.stdout)


if __name__ == '__main__':
    unittest.main()
