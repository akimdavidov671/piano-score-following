"""Thin wrapper around SyncToolbox MrMsDTW; no new DTW implementation."""
from dataclasses import dataclass
import numpy as np
from map_score_timings import validate_path, TimeMap

@dataclass(frozen=True)
class AlignmentConfig:
    step_weights: tuple = (1.5,1.5,2.0)
    threshold_rec: int = 10**6

@dataclass
class AlignmentResult:
    path: np.ndarray
    time_map: TimeMap
    diagnostics: dict


def align_features(audio, score, *, use_onsets=True, config=AlignmentConfig()):
    from synctoolbox.dtw.mrmsdtw import sync_via_mrmsdtw
    if audio.feature_rate != score.feature_rate:
        raise ValueError('Feature rates differ')
    if not np.any(audio.chroma) or not np.any(score.chroma):
        raise ValueError('Empty chroma information')
    kw = dict(f_chroma1=audio.chroma, f_chroma2=score.chroma, input_feature_rate=audio.feature_rate, step_weights=np.array(config.step_weights),threshold_rec=config.threshold_rec,verbose=False)
    if use_onsets:
        if audio.dlnco is None or score.dlnco is None or not np.any(audio.dlnco) or not np.any(score.dlnco):
            raise ValueError('Onset-enhanced alignment requires nonzero DLNCO on both sides')
        kw.update(f_onset1=audio.dlnco,f_onset2=score.dlnco)
    path = validate_path(sync_via_mrmsdtw(**kw),audio.chroma.shape[1],score.chroma.shape[1])
    tm = TimeMap(path,audio.feature_rate,audio.duration_s,score.duration_s)
    a=audio.chroma[:,path[0]]; s=score.chroma[:,path[1]]
    den=np.linalg.norm(a,axis=0)*np.linalg.norm(s,axis=0)
    valid=den>1e-12
    cosine=np.clip(np.sum(a[:,valid]*s[:,valid],axis=0)/den[valid],0,1)
    steps=np.diff(path,axis=1)
    diagnostics=dict(path_length=int(path.shape[1]), mean_chroma_cosine=float(cosine.mean()) if valid.any() else None, nonzero_chroma_pair_fraction=float(valid.mean()), horizontal_or_vertical_fraction=float(np.mean(steps.sum(axis=0)==1)), max_score_frame_audio_span_s=float(tm.span.max()), mapped_score_end_s=float(tm.score[-1]), reference_verified=False)
    return AlignmentResult(path,tm,diagnostics)
