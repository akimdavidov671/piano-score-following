"""Input validation and SyncToolbox feature adapters."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class FeatureConfig:
    audio_sr: int = 22050
    feature_rate: int = 50
    estimate_tuning: bool = True
    midi_min: int = 21
    midi_max: int = 108

    def __post_init__(self):
        if (self.audio_sr, self.feature_rate) != (22050, 50):
            raise ValueError('This implementation uses the standard 22050 Hz / 50 Hz configuration.')
        if not 21 <= self.midi_min <= self.midi_max <= 108:
            raise ValueError('Invalid piano pitch range')

@dataclass
class Features:
    chroma: np.ndarray
    dlnco: np.ndarray | None
    duration_s: float
    feature_rate: int = 50
    tuning_cents: float = 0.0
    native_sr: int | None = None

    def __post_init__(self):
        if not np.isfinite(self.duration_s) or self.duration_s <= 0 or self.feature_rate <= 0:
            raise ValueError('Invalid feature timeline')
        self.chroma = np.asarray(self.chroma, dtype=float)
        if self.chroma.ndim != 2 or self.chroma.shape[0] != 12 or self.chroma.shape[1] < 2:
            raise ValueError('Expected 12 x N chroma, N >= 2')
        if not np.isfinite(self.chroma).all() or (self.chroma < 0).any():
            raise ValueError('Invalid chroma values')
        if self.dlnco is not None:
            self.dlnco = np.asarray(self.dlnco, dtype=float)
            if self.dlnco.shape != self.chroma.shape or not np.isfinite(self.dlnco).all() or (self.dlnco < 0).any():
                raise ValueError('Invalid DLNCO features')


def bool_column(series):
    values = series.astype(str).str.strip().str.lower()
    if not values.isin(['true', 'false', '1', '0']).all():
        raise ValueError('Invalid boolean flags')
    return values.isin(['true', '1']).to_numpy()


def load_notes(annotation_path, mapping_path, duration_s, config=FeatureConfig()):
    notes = pd.read_csv(annotation_path, sep=';')
    mapping = pd.read_csv(mapping_path)
    cols = ['start', 'duration', 'pitch', 'velocity']
    notes = notes[cols].apply(pd.to_numeric, errors='raise')
    if notes.empty or len(notes) != len(mapping):
        raise ValueError('Empty annotations or mismatched mapping length')
    if not np.array_equal(mapping['annotation_row'], np.arange(1, len(notes)+1)):
        raise ValueError('Mapping row identifiers do not match annotations')
    if not np.allclose(notes[cols], mapping[cols], rtol=0, atol=1e-8):
        raise ValueError('Mapping does not match annotation data')
    if not np.isfinite(notes.to_numpy()).all():
        raise ValueError('Non-finite note data')
    if (notes.start < 0).any() or (notes.duration <= 0).any() or (notes.start + notes.duration > duration_s + 1e-7).any():
        raise ValueError('Note outside selected passage')
    if not notes.pitch.between(config.midi_min, config.midi_max).all() or not (notes.pitch % 1 == 0).all():
        raise ValueError('Unsupported MIDI pitch; inspect rather than silently discard')
    if not notes.velocity.between(1,127).all():
        raise ValueError('Invalid velocity')
    left = bool_column(mapping.clipped_at_start)
    right = bool_column(mapping.clipped_at_end)
    if not np.allclose(notes.start[left], 0, atol=1e-7) or not np.allclose((notes.start+notes.duration)[right], duration_s, atol=1e-7):
        raise ValueError('Clipping flags inconsistent with passage boundaries')
    notes['pitch'] = notes.pitch.astype(int)
    notes['instrument'] = 'Piano'  # compatibility with symbolic CSV helpers
    return notes, mapping, left


def fit_pitch_timeline(pitch, n_frames):
    """Keep the intended duration, including trailing rests; trim only extra endpoint frames."""
    pitch = np.asarray(pitch)
    if pitch.ndim != 2 or pitch.shape[0] != 128 or not np.isfinite(pitch).all():
        raise ValueError('Invalid pitch matrix')
    if pitch.shape[1] > n_frames + 2:
        raise ValueError('Unexpected pitch feature duration; check toolbox version/time units')
    if pitch.shape[1] < n_frames:
        pitch = np.pad(pitch, ((0,0),(0,n_frames-pitch.shape[1])))
    return pitch[:, :n_frames]


def extract_audio_features(path, config=FeatureConfig(), *, use_onsets=True):
    import librosa
    from synctoolbox.feature.pitch import audio_to_pitch_features
    from synctoolbox.feature.pitch_onset import audio_to_pitch_onset_features
    from synctoolbox.feature.chroma import pitch_to_chroma, quantize_chroma
    from synctoolbox.feature.dlnco import pitch_onset_features_to_DLNCO
    from synctoolbox.feature.utils import estimate_tuning
    native, sr = librosa.load(str(path), sr=None, mono=True)
    if len(native) < sr or not np.isfinite(native).all() or not np.any(native):
        raise ValueError('Audio must contain at least one second of nonzero finite signal')
    duration = len(native)/sr
    audio = librosa.resample(native, orig_sr=sr, target_sr=config.audio_sr) if sr != config.audio_sr else native
    tuning = estimate_tuning(audio, config.audio_sr) if config.estimate_tuning else 0
    if not np.isfinite(tuning):
        raise ValueError('Tuning estimation failed')
    kwargs = dict(Fs=config.audio_sr, midi_min=config.midi_min, midi_max=config.midi_max, tuning_offset=tuning, verbose=False)
    pitch = audio_to_pitch_features(f_audio=audio, feature_rate=config.feature_rate, **kwargs)
    n = int(np.ceil(duration*config.feature_rate))+1
    if abs(pitch.shape[1]-n)>2:
        raise ValueError('Unexpected audio pitch feature length')
    # Preserve native toolbox grid, except frames beyond ceil(duration * rate).
    pitch = pitch[:, :n]
    chroma = quantize_chroma(f_chroma=pitch_to_chroma(f_pitch=pitch))
    dlnco = None
    if use_onsets:
        peaks = audio_to_pitch_onset_features(f_audio=audio, **kwargs)
        dlnco = pitch_onset_features_to_DLNCO(f_peaks=peaks, feature_rate=config.feature_rate, feature_sequence_length=chroma.shape[1], visualize=False)
    return Features(chroma, dlnco, duration, config.feature_rate, float(tuning), int(sr))


def extract_score_features(annotation_path, mapping_path, duration_s, config=FeatureConfig(), *, use_onsets=True):
    from synctoolbox.feature.csv_tools import df_to_pitch_features, df_to_pitch_onset_features
    from synctoolbox.feature.chroma import pitch_to_chroma, quantize_chroma
    from synctoolbox.feature.dlnco import pitch_onset_features_to_DLNCO
    notes, mapping, left = load_notes(annotation_path, mapping_path, duration_s, config)
    kwargs = dict(midi_min=config.midi_min, midi_max=config.midi_max, visualize=False)
    pitch = df_to_pitch_features(notes, feature_rate=config.feature_rate, **kwargs)
    # Guard against accidental time-unit mismatches before padding real trailing rests.
    expected_notes = int(np.ceil((notes.start+notes.duration).max()*config.feature_rate))
    if abs(pitch.shape[1]-expected_notes)>3:
        raise ValueError(f'Unexpected score pitch length {pitch.shape[1]} vs {expected_notes}; inspect installed API')
    n = int(np.ceil(duration_s*config.feature_rate))+1
    pitch = fit_pitch_timeline(pitch,n)
    chroma = quantize_chroma(f_chroma=pitch_to_chroma(f_pitch=pitch))
    dlnco = None
    if use_onsets:
        attacks = notes.loc[~left].copy()
        if attacks.empty:
            dlnco = np.zeros_like(chroma)
        else:
            peaks = df_to_pitch_onset_features(attacks, **kwargs)
            dlnco = pitch_onset_features_to_DLNCO(f_peaks=peaks, feature_rate=config.feature_rate, feature_sequence_length=chroma.shape[1], visualize=False)
    return Features(chroma, dlnco, duration_s, config.feature_rate)
