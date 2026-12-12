"""Conservative mapping of symbolic events through a DTW path."""
import numpy as np
import pandas as pd
from extract_sync_features import bool_column


def validate_path(path, n_audio, n_score):
    p = np.asarray(path)
    if p.ndim != 2 or p.shape[0] != 2 or p.shape[1] < 2 or not np.isfinite(p).all() or not np.equal(p,np.floor(p)).all():
        raise ValueError('Expected integer warping path of shape (2,L)')
    p = p.astype(np.int64)
    if not np.array_equal(p[:,0],[0,0]) or not np.array_equal(p[:,-1],[n_audio-1,n_score-1]):
        raise ValueError('Path does not cover both feature sequences globally')
    steps = np.diff(p, axis=1)
    if (steps<0).any() or (steps>1).any() or (steps.sum(axis=0)==0).any():
        raise ValueError('Path is not a contiguous monotone unit-step DTW path')
    return p


class TimeMap:
    """Median audio time for each score frame, then linear interpolation.

    No extrapolation. Endpoint feature times may exceed physical duration by
    a fraction of a frame; cap these coordinates at the physical boundary.
    Mapping remains nondecreasing, not necessarily strictly increasing.
    """
    def __init__(self, path, rate, audio_duration, score_duration):
        self.rate = rate
        self.audio_duration = audio_duration
        self.score_duration = score_duration
        p = validate_path(path, int(np.max(path[0]))+1, int(np.max(path[1]))+1)
        audio = np.minimum(p[0]/rate, audio_duration)
        score = np.minimum(p[1]/rate, score_duration)
        self.score, starts, counts = np.unique(score, return_index=True, return_counts=True)
        self.audio = np.array([np.median(audio[i:i+n]) for i,n in zip(starts,counts)])
        self.span = np.array([np.ptp(audio[i:i+n]) for i,n in zip(starts,counts)])
        if len(self.score)<2 or (np.diff(self.audio)<-1e-10).any():
            raise ValueError('Degenerate or nonmonotone mapping')

    def __call__(self, seconds):
        x = np.asarray(seconds, dtype=float)
        # Tolerance only for decimal serialization of exact endpoints.
        valid = np.isfinite(x) & (x>=self.score[0]-1e-8) & (x<=self.score[-1]+1e-8)
        return np.where(valid, np.interp(x,self.score,self.audio), np.nan)


def map_notes(notes, mapping, time_map):
    out = mapping.copy()
    start = time_map(notes.start)
    end = time_map(notes.start + notes.duration)
    left = bool_column(mapping.clipped_at_start)
    right = bool_column(mapping.clipped_at_end)
    out['estimated_segment_start_s'] = start
    out['estimated_segment_end_s'] = end
    out['estimated_onset_s'] = np.where(left,np.nan,start)
    out['estimated_offset_s'] = np.where(right,np.nan,end)
    out['estimated_segment_duration_s'] = end-start
    out['timing_issue'] = np.where(~np.isfinite(start+end),'outside_mapping',np.where(end<=start,'collapsed_interval',''))
    out['reference_verified'] = False
    return out


def map_states(states, time_map):
    out = states.copy()
    if out.empty:
        raise ValueError('Empty localized state table')
    a = out.local_start_s.to_numpy(float); b = out.local_end_s.to_numpy(float)
    ids = out.state_index.to_numpy(int)
    if not np.isfinite(np.r_[a,b]).all() or (b<=a).any() or not np.allclose(a[1:],b[:-1],rtol=0,atol=1e-8) or not np.all(np.diff(ids)==1):
        raise ValueError('Invalid state continuity')
    if not np.isclose(a[0],0,rtol=0,atol=1e-8) or not np.isclose(b[-1],time_map.score_duration,rtol=0,atol=1e-8):
        raise ValueError('State timeline does not cover selected passage')
    if not np.array_equal(out.excerpt_state_index,np.arange(1,len(out)+1)):
        raise ValueError('Invalid local state identifiers')
    start = time_map(a); end = time_map(b)
    out['estimated_segment_start_s'] = start
    out['estimated_segment_end_s'] = end
    out['estimated_state_onset_s'] = np.where(bool_column(out.clipped_at_start),np.nan,start)
    out['estimated_state_duration_s'] = end-start
    out['timing_issue'] = np.where(~np.isfinite(start+end),'outside_mapping',np.where(end<=start,'collapsed_interval',''))
    out['shorter_than_model_frame'] = np.isfinite(end-start) & (end-start<0.016)
    out['reference_verified'] = False
    return out
