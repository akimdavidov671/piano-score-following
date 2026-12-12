"""Read-only audit of selected fine alignments. Run from PW with python alignment/synctoolbox/validate_batch_results.py."""
import argparse
import json
from pathlib import Path
from fractions import Fraction
import wave
import numpy as np
import pandas as pd

METHODS = ('dlnco',)
BASE = Path('alignment/synctoolbox/results')
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ATOL = 1e-8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(a, b, label):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape and np.allclose(a, b, atol=ATOL, rtol=0, equal_nan=True), label)


def flags(values):
    v = pd.Series(values).astype(str).str.lower().str.strip()
    require(v.isin(['true', 'false', '1', '0']).all(), 'Invalid Boolean values')
    return v.isin(['true', '1']).to_numpy()


def preserved(source, output):
    require(len(source) == len(output), 'Event count changed')
    for c in source:
        require(c in output, f'Missing original column {c}')
        a, b = source[c], output[c]
        if pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a):
            equal(a, b, f'Changed original field {c}')
        else:
            require(a.fillna('').astype(str).equals(b.fillna('').astype(str)), f'Changed original field {c}')


def audit(row, record, directory, root, warn):
    def source(key):
        return root / Path(row[key])
    settings = json.loads((directory / 'alignment_settings.json').read_text())
    for k in ('excerpt', 'method', 'status', 'review_status', 'fine_alignment_role'):
        require(settings[k] == record[k], f'Settings/summary mismatch: {k}')
    for k in ('review_status', 'fine_alignment_role'):
        require(settings[k] == row[k], f'Manifest mismatch: {k}')
    require(settings['status'] == 'computed_unverified', 'Unexpected status')
    require(not flags([settings['reference_verified'], record['reference_verified'], row['reference_verified']]).any(), 'Unexpected verified reference')
    for k in ('audio_file', 'annotation_csv', 'mapping_csv', 'states_csv'):
        require((root / Path(settings[k])).resolve() == source(k).resolve(), f'Source path mismatch: {k}')
    for k in ('start_q_exact', 'end_q_exact', 'bpm_nominal'):
        require(Fraction(str(settings[k])) == Fraction(str(row[k])), f'Boundary metadata mismatch: {k}')
    start, end, bpm = (Fraction(str(row[k])) for k in ('start_q_exact', 'end_q_exact', 'bpm_nominal'))
    duration = float((end-start)*60/bpm)
    meta = json.loads(source('metadata_json').read_text())
    require(tuple(Fraction(str(meta[k])) for k in ('score_start_quarter_absolute','score_end_quarter_absolute','bpm_nominal')) == (start,end,bpm), 'Score metadata mismatch')
    equal([duration]*2, [settings['score_duration_s'], row['passage_duration_s']], 'Score duration mismatch')
    with wave.open(str(source('audio_file')), 'rb') as wav:
        sr = wav.getframerate(); audio_duration = wav.getnframes()/sr
    equal(audio_duration, settings['audio_duration_s'], 'Audio duration mismatch')
    require(sr == settings['native_audio_sr'], 'Native sample rate mismatch')
    require(settings['feature_config'] == dict(audio_sr=22050, feature_rate=50, estimate_tuning=True, midi_min=21, midi_max=108), 'Unexpected feature configuration')
    require(settings['alignment_config'] == dict(step_weights=[1.5,1.5,2.0], threshold_rec=1000000), 'Unexpected alignment configuration')
    require(settings['pitch_shift_semitones']==0 and settings['mapping_policy']=='median per score frame; linear interpolation; no extrapolation', 'Unexpected mapping or pitch policy')
    rate = 50
    with np.load(directory.parent/'features.npz', allow_pickle=False) as f:
        arrays = {k:f[k] for k in ('audio_chroma','score_chroma','audio_dlnco','score_dlnco')}
    for k,v in arrays.items():
        require(v.ndim==2 and v.shape[0]==12 and v.shape[1]>=2 and np.isfinite(v).all() and (v>=0).all(), f'Invalid feature array {k}')
        require(v.shape==arrays[k.split('_')[0]+'_chroma'].shape, f'Feature shape mismatch {k}')
        require(np.any(v), f'Empty feature information {k}')
    a,s = arrays['audio_chroma'],arrays['score_chroma']
    require(abs(a.shape[1]-(int(np.ceil(audio_duration*rate))+1))<=2, 'Audio feature duration mismatch')
    require(s.shape[1]==int(np.ceil(duration*rate))+1, 'Score feature duration mismatch')
    p = np.load(directory/'warping_path.npy', allow_pickle=False)
    require(p.ndim==2 and p.shape[0]==2 and p.shape[1]>=2 and np.isfinite(p).all() and np.equal(p,np.floor(p)).all(), 'Invalid path array')
    p=p.astype(np.int64); steps=np.diff(p,axis=1)
    require((p[:,0]==[0,0]).all() and (p[:,-1]==[a.shape[1]-1,s.shape[1]-1]).all() and (steps>=0).all() and (steps<=1).all() and (steps.sum(axis=0)>0).all(), 'Invalid global unit-step path')
    pc=pd.read_csv(directory/'warping_path.csv')
    for k,v in dict(audio_frame=p[0],score_frame=p[1],audio_time_s=p[0]/rate,local_score_time_s=p[1]/rate,absolute_score_q=float(start)+p[1]/rate*float(bpm)/60).items():
        equal(pc[k],v,f'Path CSV mismatch: {k}')
    # Independently reconstruct the exported mapping, including endpoint capping.
    grouped=pd.DataFrame({'score':np.minimum(p[1]/rate,duration),'audio':np.minimum(p[0]/rate,audio_duration)}).groupby('score',sort=True).audio
    x=grouped.median().index.to_numpy(); y=grouped.median().to_numpy(); span=(grouped.max()-grouped.min()).to_numpy()
    require(len(x)>=2 and (np.diff(y)>=-ATOL).all() and (y>=0).all() and (y<=audio_duration+ATOL).all(), 'Invalid time mapping')
    tm=pd.read_csv(directory/'time_map.csv')
    for k,v in dict(local_score_time_s=x,estimated_audio_time_s=y,audio_span_s=span).items(): equal(tm[k],v,f'Time map mismatch: {k}')
    def interp(t):
        t=np.asarray(t,float)
        return np.where(np.isfinite(t)&(t>=x[0]-ATOL)&(t<=x[-1]+ATOL),np.interp(t,x,y),np.nan)
    notes=pd.read_csv(source('annotation_csv'),sep=';'); mapping=pd.read_csv(source('mapping_csv')); states=pd.read_csv(source('states_csv'))
    cols=['start','duration','pitch','velocity']
    require(len(notes)>0 and len(notes)==len(mapping), 'Invalid annotation count')
    equal(notes[cols],mapping[cols],'Annotation/mapping mismatch')
    equal(mapping.annotation_row,np.arange(1,len(notes)+1),'Annotation row mismatch')
    require(np.isfinite(notes[cols]).all().all() and (notes.start>=0).all() and (notes.duration>0).all() and (notes.start+notes.duration<=duration+1e-7).all() and notes.pitch.between(21,108).all() and (notes.pitch%1==0).all() and notes.velocity.eq(80).all(),'Invalid note annotations')
    left,right=flags(mapping.clipped_at_start),flags(mapping.clipped_at_end)
    equal(notes.start[left],np.zeros(left.sum()),'Invalid left clipping')
    equal((notes.start+notes.duration)[right],np.full(right.sum(),duration),'Invalid right clipping')
    require(len(states)>0,'Empty states')
    sa,sb=states.local_start_s.to_numpy(float),states.local_end_s.to_numpy(float)
    require(np.isfinite(np.r_[sa,sb]).all() and (sb>sa).all() and (np.diff(states.state_index)==1).all(),'Invalid source state sequence')
    equal(sa[1:],sb[:-1],'Discontinuous source states'); equal([sa[0],sb[-1]],[0,duration],'State coverage mismatch')
    equal(states.excerpt_state_index,np.arange(1,len(states)+1),'Local state index mismatch')
    require(len(states)==int(row['state_count']) and states.state_index.iloc[0]==int(row['first_state_index']) and states.state_index.iloc[-1]==int(row['last_state_index']),'State manifest mismatch')
    if 'full_states_csv' in row and pd.notna(row['full_states_csv']):
        full=pd.read_csv(source('full_states_csv')); original=full[full.state_index.isin(states.state_index)].reset_index(drop=True)
        preserved(original,states.reset_index(drop=True))
    counts={}
    for kind,src,lo,hi in [('note',mapping,notes.start,notes.start+notes.duration),('state',states,sa,sb)]:
        out=pd.read_csv(directory/f'{kind}_timing_estimates.csv'); preserved(src,out)
        u,v=interp(lo),interp(hi); d=v-u
        expected=dict(estimated_segment_start_s=u,estimated_segment_end_s=v)
        if kind=='note':
            expected.update(estimated_onset_s=np.where(left,np.nan,u),estimated_offset_s=np.where(right,np.nan,v),estimated_segment_duration_s=d)
        else:
            expected.update(estimated_state_onset_s=np.where(flags(states.clipped_at_start),np.nan,u),estimated_state_duration_s=d)
            short=np.isfinite(d)&(d<0.016)
            # Floating-point rounding at exactly 16 ms is not a substantive mismatch.
            require(not ((flags(out.shorter_than_model_frame)!=short)&(~np.isclose(d,.016,rtol=0,atol=ATOL))).any(),'Short-state flags disagree')
            counts['short_states']=int(flags(out.shorter_than_model_frame).sum())
        for k,z in expected.items(): equal(out[k],z,f'{kind} mapping mismatch: {k}')
        require(not flags(out.reference_verified).any(),f'{kind} unexpectedly verified')
        require(not (d < -ATOL).any(),f'Negative {kind} duration')
        issue=np.where(~np.isfinite(u+v),'outside_mapping',np.where(v<=u,'collapsed_interval',''))
        require(np.array_equal(out.timing_issue.fillna('').to_numpy(),issue),f'{kind} issue flags disagree')
        counts[f'{kind}_timing_issues']=int(np.count_nonzero(issue!=''))
        if counts[f'{kind}_timing_issues']: warn(f'{kind}_timing_issues',str(counts[f'{kind}_timing_issues']))
    if counts['short_states']: warn('short_states',str(counts['short_states']))
    if row['fine_alignment_role']=='exploratory': warn('exploratory','Unresolved passage; not a reference')
    aa,ss=a[:,p[0]],s[:,p[1]]; den=np.linalg.norm(aa,axis=0)*np.linalg.norm(ss,axis=0); valid=den>1e-12
    require(valid.any(),'No nonzero chroma pairs')
    diag=dict(path_length=p.shape[1],mean_chroma_cosine=float(np.clip((aa[:,valid]*ss[:,valid]).sum(axis=0)/den[valid],0,1).mean()),nonzero_chroma_pair_fraction=valid.mean(),horizontal_or_vertical_fraction=(steps.sum(axis=0)==1).mean(),max_score_frame_audio_span_s=span.max(),mapped_score_end_s=x[-1],**counts)
    for k,v in diag.items():
        equal(v,settings[k],f'Settings diagnostic mismatch: {k}'); equal(v,record[k],f'Summary diagnostic mismatch: {k}')
    return diag, settings['synctoolbox_version']


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=PROJECT_ROOT); p.add_argument('--manifest',type=Path); p.add_argument('--alignments',type=Path,default=BASE/'fine_alignments'); p.add_argument('--output',type=Path,default=BASE/'validation'); args=p.parse_args(argv)
    root=args.root.resolve(); output=root/args.output; output.mkdir(parents=True,exist_ok=True)
    issues=[]; results=[]; versions=set()
    def issue(excerpt,method,severity,code,message): issues.append(dict(excerpt=excerpt,method=method,severity=severity,code=code,message=message))
    manifest=pd.read_csv(root/(args.manifest or BASE/'localized_passages/localized_passage_manifest.csv'),dtype={'start_q_exact':str,'end_q_exact':str,'bpm_nominal':str})
    require(manifest.excerpt.is_unique,'Duplicate manifest excerpts')
    if len(manifest)!=50 or manifest.fine_alignment_role.value_counts().to_dict()!={'candidate':49,'exploratory':1}: issue('dataset','','error','manifest_counts','Expected 49 candidates and one exploratory excerpt')
    for folder in [root/args.alignments]:
        rows=manifest; expected={(e,m) for e in rows.excerpt for m in METHODS}
        try: summary=pd.read_csv(folder/'alignment_summary.csv')
        except Exception as exc:
            issue('dataset','','error','summary_unreadable',str(exc)); summary=pd.DataFrame(columns=['excerpt','method','status'])
        if 'method' not in summary: summary['method']=''
        for rec in summary.to_dict('records'):
            if rec['method'] == 'chroma':
                continue  # optional baseline, not part of selected alignment audit
            if rec['status']!='computed_unverified': issue(rec['excerpt'],str(rec['method']),'error','failed_execution',str(rec.get('error',rec['status'])))
            elif (rec['excerpt'],rec['method']) not in expected: issue(rec['excerpt'],rec['method'],'error','unexpected_result',str(folder))
        for row in rows.to_dict('records'):
            e=row['excerpt']; role=row['fine_alignment_role']
            for m in METHODS:
                before=len(issues); result=dict(excerpt=e,method=m,fine_alignment_role=role,review_status=row['review_status'])
                try:
                    records=summary[summary.excerpt.eq(e)&summary.method.eq(m)&summary.status.eq('computed_unverified')]
                    require(len(records)==1,f'Expected one successful summary row, found {len(records)}')
                    rec=records.iloc[0].to_dict(); directory=folder/e/m
                    require((root/Path(rec['result_dir'])).resolve()==directory.resolve(),'Result directory mismatch')
                    diag,version=audit(row,rec,directory,root,lambda c,msg:issue(e,m,'warning',c,msg)); result.update(diag); versions.add(version)
                except Exception as exc: issue(e,m,'error','audit_failed',f'{type(exc).__name__}: {exc}')
                current=issues[before:]; result['validation_status']='error' if any(i['severity']=='error' for i in current) else ('warning' if current else 'pass'); results.append(result)
    if len(versions)>1: issue('dataset','','error','version_mismatch',str(sorted(versions)))
    df=pd.DataFrame(results); idf=pd.DataFrame(issues,columns=['excerpt','method','severity','code','message'])
    report=dict(expected_alignments=len(manifest)*len(METHODS),checked_alignments=len(df),status_counts=df.validation_status.value_counts().to_dict(),errors=int(idf.severity.eq('error').sum()),warnings=int(idf.severity.eq('warning').sum()),synctoolbox_versions=sorted(versions),musical_accuracy_verified=False)
    df.to_csv(output/'validation_summary.csv',index=False); idf.to_csv(output/'validation_issues.csv',index=False); (output/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2)); print('Reports:',output)
    if not idf.empty: print(idf.to_string(index=False))
    return int(report['errors']>0)

if __name__=='__main__': raise SystemExit(main())
