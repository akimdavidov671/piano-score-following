"""CLI and reusable per-excerpt orchestration. Never modifies input files."""
import argparse
from dataclasses import asdict
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

BASE = Path("alignment/synctoolbox/results")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
from extract_sync_features import FeatureConfig, extract_audio_features, extract_score_features, load_notes
from run_fine_alignment import AlignmentConfig, align_features
from map_score_timings import map_notes, map_states


def align_excerpt(row, root, output, *, methods=('chroma','dlnco'), features=FeatureConfig(), alignment=AlignmentConfig()):
    root=Path(root); output=Path(output)
    def portable(path):
        path = Path(path).resolve()
        return str(path.relative_to(root.resolve())) if path.is_relative_to(root.resolve()) else str(path)
    def source(key):
        p=root/Path(row[key]);
        if not p.is_file(): raise FileNotFoundError(p)
        return p
    excerpt=str(row['excerpt'])
    if Path(excerpt).name != excerpt or excerpt in ('.','..'):
        raise ValueError('Unsafe excerpt name')
    if not methods or not set(methods)<= {'chroma','dlnco'}: raise ValueError('Invalid methods')
    destination=output/excerpt
    if destination.exists(): raise FileExistsError(f'{destination} already exists; choose a fresh output directory')
    annotation=source('annotation_csv'); mapping=source('mapping_csv'); states_path=source('states_csv'); audio_path=source('audio_file')
    meta=json.loads(source('metadata_json').read_text())
    start=Fraction(str(row['start_q_exact'])); end=Fraction(str(row['end_q_exact'])); bpm=Fraction(str(row['bpm_nominal']))
    if (start,end,bpm)!=tuple(Fraction(meta[k]) for k in ('score_start_quarter_absolute','score_end_quarter_absolute','bpm_nominal')):
        raise ValueError('Passage metadata and manifest disagree')
    duration=float((end-start)*60/bpm)
    if duration<=0 or not np.isclose(duration,float(row['passage_duration_s']),rtol=0,atol=1e-7): raise ValueError('Inconsistent score duration')
    notes,note_mapping,_=load_notes(annotation,mapping,duration,features)
    states=pd.read_csv(states_path)
    onsets='dlnco' in methods
    audio=extract_audio_features(audio_path,features,use_onsets=onsets)
    score=extract_score_features(annotation,mapping,duration,features,use_onsets=onsets)
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    # Stage all files; failed excerpts do not leave a partially successful result directory.
    with tempfile.TemporaryDirectory(dir=output,prefix='.staging-') as tmp:
        stage=Path(tmp)/excerpt; stage.mkdir()
        arrays=dict(audio_chroma=audio.chroma,score_chroma=score.chroma)
        if onsets: arrays.update(audio_dlnco=audio.dlnco,score_dlnco=score.dlnco)
        np.savez_compressed(stage/'features.npz',**arrays)
        for method in methods:
            result=align_features(audio,score,use_onsets=method=='dlnco',config=alignment)
            directory=stage/method; directory.mkdir()
            path=result.path; rate=features.feature_rate
            np.save(directory/'warping_path.npy',path)
            pd.DataFrame(dict(audio_frame=path[0],score_frame=path[1],audio_time_s=path[0]/rate,local_score_time_s=path[1]/rate,absolute_score_q=float(start)+path[1]/rate*float(bpm)/60)).to_csv(directory/'warping_path.csv',index=False)
            pd.DataFrame(dict(local_score_time_s=result.time_map.score,estimated_audio_time_s=result.time_map.audio,audio_span_s=result.time_map.span)).to_csv(directory/'time_map.csv',index=False)
            n=map_notes(notes,note_mapping,result.time_map); s=map_states(states,result.time_map)
            n.to_csv(directory/'note_timing_estimates.csv',index=False); s.to_csv(directory/'state_timing_estimates.csv',index=False)
            diag=dict(result.diagnostics,note_timing_issues=int(n.timing_issue.ne('').sum()),state_timing_issues=int(s.timing_issue.ne('').sum()),short_states=int(s.shorter_than_model_frame.sum()))
            record=dict(excerpt=excerpt,method=method,status='computed_unverified',review_status=row['review_status'],fine_alignment_role=row['fine_alignment_role'],result_dir=portable(destination/method),**diag)
            settings=dict(record,feature_config=asdict(features),alignment_config=asdict(alignment),synctoolbox_version=version('synctoolbox'),native_audio_sr=audio.native_sr,audio_duration_s=audio.duration_s,score_duration_s=duration,tuning_cents=audio.tuning_cents,start_q_exact=str(start),end_q_exact=str(end),bpm_nominal=str(bpm),audio_file=portable(audio_path),annotation_csv=portable(annotation),mapping_csv=portable(mapping),states_csv=portable(states_path),mapping_policy='median per score frame; linear interpolation; no extrapolation',pitch_shift_semitones=0)
            (directory/'alignment_settings.json').write_text(json.dumps(settings,indent=2,allow_nan=False)+'\n')
            records.append(record)
        stage.rename(destination)
    return records


def run_batch(manifest, root, output, *, excerpt=None, include_exploratory=False, methods=('chroma','dlnco'), features=FeatureConfig(), alignment=AlignmentConfig()):
    manifest=pd.read_csv(manifest,dtype={'start_q_exact':str,'end_q_exact':str,'bpm_nominal':str})
    if not manifest.excerpt.is_unique: raise ValueError('Duplicate manifest excerpts')
    if excerpt is not None:
        manifest=manifest[manifest.excerpt.eq(excerpt)]
        if manifest.empty: raise ValueError(f'Excerpt not found: {excerpt}')
    if not include_exploratory: manifest=manifest[manifest.fine_alignment_role.ne('exploratory')]
    if manifest.empty: raise ValueError('No eligible excerpts; use --include-exploratory explicitly if intended')
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    summary_path=output/'alignment_summary.csv'
    if summary_path.exists(): raise FileExistsError(f'{summary_path} already exists; use fresh output directory')
    records=[]
    for row in manifest.to_dict('records'):
        print(f"Aligning {row['excerpt']}",flush=True)
        try: records.extend(align_excerpt(row,root,output,methods=methods,features=features,alignment=alignment))
        except Exception as exc:
            records.append(dict(excerpt=row['excerpt'],status='failed',error=f'{type(exc).__name__}: {exc}',reference_verified=False))
            print(records[-1]['error'],flush=True)
        pd.DataFrame(records).to_csv(summary_path,index=False)
    return pd.DataFrame(records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=PROJECT_ROOT)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--output',type=Path,help='Output directory (default: alignment/synctoolbox/results/fine_alignments)')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--excerpt'); mode.add_argument('--all',action='store_true')
    p.add_argument('--method',choices=['chroma','dlnco','both'],default='dlnco')
    p.add_argument('--include-exploratory',action='store_true'); p.add_argument('--no-tuning',action='store_true')
    a=p.parse_args(); manifest=a.manifest or a.root/BASE/'localized_passages/localized_passage_manifest.csv'
    df=run_batch(manifest,a.root,a.output or a.root/BASE/'fine_alignments',excerpt=a.excerpt,include_exploratory=a.include_exploratory,methods=('chroma','dlnco') if a.method=='both' else (a.method,),features=FeatureConfig(estimate_tuning=not a.no_tuning))
    print(df.to_string(index=False)); return int(df.status.eq('failed').any())

if __name__=='__main__': raise SystemExit(main())
