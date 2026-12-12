"""Run actual SyncToolbox on a synthetic 8 kHz performance with known timings."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import write
from extract_sync_features import FeatureConfig, extract_audio_features, extract_score_features
from run_fine_alignment import align_features


def main():
    sr=8000; stretch=1.3
    pitches=[60,64,67,62,69,65,71,60]
    starts=np.arange(len(pitches))*0.5
    notes=pd.DataFrame(dict(start=starts,duration=.42,pitch=pitches,velocity=80))
    score_duration=4.; audio_duration=score_duration*stretch
    audio=np.zeros(round(audio_duration*sr))
    for r in notes.itertuples():
        start=round(r.start*stretch*sr); length=round(r.duration*stretch*sr)
        t=np.arange(length)/sr; f=440*2**((r.pitch-69)/12)
        env=np.minimum(t/.012,1)*np.minimum((length/sr-t)/.035,1)
        audio[start:start+length]=.35*env*(np.sin(2*np.pi*f*t)+.3*np.sin(4*np.pi*f*t))
    with tempfile.TemporaryDirectory() as d:
        d=Path(d); a=d/'audio.wav'; n=d/'notes.csv'; m=d/'mapping.csv'
        write(a,sr,np.asarray(audio*32767,dtype=np.int16)); notes.to_csv(n,sep=';',index=False)
        notes.assign(annotation_row=np.arange(1,len(notes)+1),clipped_at_start=False,clipped_at_end=False).to_csv(m,index=False)
        cfg=FeatureConfig(estimate_tuning=False)
        af=extract_audio_features(a,cfg); sf=extract_score_features(n,m,score_duration,cfg)
        for onsets in (False,True):
            result=align_features(af,sf,use_onsets=onsets)
            estimates=result.time_map(starts[1:]); errors=np.abs(estimates-starts[1:]*stretch)
            print(('chroma+DLNCO' if onsets else 'chroma'), 'median onset error (s):',np.median(errors),'max:',np.max(errors),flush=True)
            if not np.isfinite(errors).all() or np.median(errors)>.15 or np.max(errors)>.35:
                raise RuntimeError('Synthetic timing sanity check failed (heuristic smoke-test tolerance)')
    print('Synthetic integration test passed; not evidence of real-recording accuracy.')

if __name__=='__main__': main()
