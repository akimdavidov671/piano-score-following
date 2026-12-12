"""Fast deterministic tests; optional actual SyncToolbox integration test."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from extract_sync_features import Features, fit_pitch_timeline, load_notes
from map_score_timings import TimeMap, validate_path, map_notes, map_states

class SanityTests(unittest.TestCase):
    def test_identity(self):
        p=np.tile(np.arange(6),(2,1)); t=TimeMap(p,50,.1,.1)
        np.testing.assert_allclose(t([0,.01,.05,.1]),[0,.01,.05,.1]); self.assertTrue(np.isnan(t(.2)))
    def test_repeated_score_frames(self):
        p=np.array([[0,1,2,3],[0,1,1,2]])
        t=TimeMap(p,50,.06,.04); self.assertAlmostEqual(float(t(.02)),.03)
    def test_invalid_path(self):
        for p in (np.array([[0,2],[0,2]]),np.array([[0,1,0],[0,1,2]]),np.array([[0,0],[0,0]])):
            with self.assertRaises(ValueError): validate_path(p,3,3)
    def test_clipped_notes(self):
        notes=pd.DataFrame({'start':[0,.04],'duration':[.04,.06]})
        m=pd.DataFrame({'clipped_at_start':[True,False],'clipped_at_end':[False,True]})
        t=TimeMap(np.tile(np.arange(6),(2,1)),50,.1,.1); n=map_notes(notes,m,t)
        self.assertTrue(np.isnan(n.estimated_onset_s[0])); self.assertTrue(np.isnan(n.estimated_offset_s[1])); self.assertAlmostEqual(n.estimated_onset_s[1],.04)
    def test_state_ids_and_collapsed(self):
        states=pd.DataFrame(dict(state_index=[42,43],excerpt_state_index=[1,2],local_start_s=[0,.02],local_end_s=[.02,.04],clipped_at_start=[True,False]))
        t=TimeMap(np.array([[0,0,1],[0,1,2]]),50,.02,.04); s=map_states(states,t)
        self.assertEqual(s.state_index.tolist(),[42,43]); self.assertEqual(s.timing_issue[0],'collapsed_interval'); self.assertTrue(np.isnan(s.estimated_state_onset_s[0])); self.assertFalse(s.reference_verified.any())
    def test_trailing_rest(self):
        p=fit_pitch_timeline(np.ones((128,4)),8); self.assertEqual(p.shape,(128,8)); self.assertFalse(p[:,4:].any())
    def test_bad_features(self):
        with self.assertRaises(ValueError): Features(np.ones((12,4)),np.ones((12,3)),.06)
    def test_mapping_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a.csv'; m=Path(d)/'m.csv'
            notes=pd.DataFrame(dict(start=[0,.04],duration=[.04,.06],pitch=[60,64],velocity=[80,80])); notes.to_csv(a,sep=';',index=False)
            mapping=notes.assign(annotation_row=[1,2],clipped_at_start=[True,False],clipped_at_end=[False,False]); mapping.to_csv(m,index=False)
            _,_,left=load_notes(a,m,.1); self.assertEqual(left.tolist(),[True,False])
            mapping.loc[0,'pitch']=61; mapping.to_csv(m,index=False)
            with self.assertRaises(ValueError): load_notes(a,m,.1)

if __name__=='__main__': unittest.main()
