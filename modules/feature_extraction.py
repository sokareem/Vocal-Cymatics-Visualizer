"""
Audio Feature Extraction Module

Extracts comprehensive audio features for 3D visualization:
- Pitch contours (YIN algorithm)
- Timbre (MFCC coefficients)
- Chroma (pitch class profiles)
- Rhythm (onset, tempo, beat)
- Amplitude envelopes
- Spectral characteristics

Inspired by Lucio Arese's feature extraction for bioacoustic visualization.
"""

import numpy as np
import librosa
import scipy.signal
import scipy.stats
from typing import Dict, Optional, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class AudioFeatureExtractor:
    """
    Comprehensive audio feature extraction for cymatics visualization.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize feature extractor with configuration.
        
        Args:
            config: Dictionary containing audio and feature extraction parameters
        """
        self.sample_rate = config['audio']['sample_rate']
        self.hop_length = config['audio']['hop_length']
        self.frame_length = config['audio']['frame_length']
        self.n_mfcc = config['features']['mfcc']['n_mfcc']
        self.n_mels = config['features']['mfcc']['n_mels']
        self.n_chroma = config['features']['chroma']['n_chroma']
        self.pitch_method = config['features']['pitch']['method']
        self.fmin = config['features']['pitch']['fmin']
        self.fmax = config['features']['pitch']['fmax']

        spectral_cfg = config.get('features', {}).get('spectral', {})
        self.band_count = int(spectral_cfg.get('band_count', 8))

        poly_cfg = config.get('features', {}).get('polyphony', {})
        self.max_peaks_per_frame = int(max(1, poly_cfg.get('max_peaks_per_frame', 1)))
        
    def extract_all_features(self, y: np.ndarray, sr: Optional[int] = None) -> Dict:
        """
        Extract all audio features from waveform.
        
        Args:
            y: Audio time series
            sr: Sample rate (uses config default if None)
            
        Returns:
            Dictionary containing all extracted features
        """
        if sr is None:
            sr = self.sample_rate
            
        # Ensure mono
        if y.ndim > 1:
            y = librosa.to_mono(y)
            
        # Normalize
        y = librosa.util.normalize(y)
        
        features: Dict = {}

        # Duration (seconds)
        duration = len(y) / sr
        features['duration'] = float(duration)
        
        # Extract pitch
        features['pitch'] = self._extract_pitch(y, sr)
        
        # Extract timbre (MFCC)
        features['mfcc'] = self._extract_mfcc(y, sr)
        features['mfcc_mean'] = np.mean(features['mfcc'], axis=0)
        
        # Extract chroma (pitch class)
        features['chroma'] = self._extract_chroma(y, sr)
        
        # Extract amplitude envelope
        features['amplitude'] = self._extract_amplitude(y, sr)
        
        # Extract spectral features
        spectral = self._extract_spectral_features(y, sr)
        features.update(spectral)
        
        # Extract rhythm features
        rhythm = self._extract_rhythm_features(y, sr)
        features.update(rhythm)
        
        # Compute frame-by-frame aggregate representations
        features['timbre_aggregate'] = self._aggregate_mfcc(features['mfcc'])

        # Frame alignment:
        # Use amplitude as the stable reference frame count, and only align arrays
        # that look like true frame-wise series (same length as amplitude, or +/- 1).
        amp = features.get('amplitude', None)
        n_frames = int(len(amp)) if isinstance(amp, np.ndarray) else 0

        if n_frames > 0:
            features['time'] = librosa.frames_to_time(
                np.arange(n_frames), sr=sr, hop_length=self.hop_length
            ).astype(np.float32)

            for k, v in list(features.items()):
                if not isinstance(v, np.ndarray):
                    continue

                # Skip non-frame series (e.g., beat_frames, beat_times) that do not match.
                if v.ndim == 1:
                    if v.shape[0] in {n_frames, n_frames + 1}:
                        features[k] = v[:n_frames]
                elif v.ndim == 2:
                    if v.shape[1] in {n_frames, n_frames + 1}:
                        features[k] = v[:, :n_frames]
        else:
            features['time'] = np.zeros(0, dtype=np.float32)
        
        return features
    
    def _extract_pitch(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract pitch contour using YIN algorithm.
        
        Returns pitch in Hz (0 for unvoiced frames).
        """
        if self.pitch_method == 'yin':
            # Use pyin for probabilistic YIN (more robust)
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y,
                fmin=self.fmin,
                fmax=self.fmax,
                sr=sr,
                hop_length=self.hop_length,
                frame_length=self.frame_length
            )
            # Replace NaN with 0
            f0 = np.nan_to_num(f0, nan=0.0)
        else:
            # Fallback to spectral-based pitch estimation
            f0 = self._estimate_pitch_spectral(y, sr)
            
        return f0
    
    def _estimate_pitch_spectral(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Fallback pitch estimation using spectral analysis.
        """
        # Compute harmonic component
        y_harmonic = librosa.effects.harmonic(y)
        
        # Get spectral peaks
        S = np.abs(librosa.stft(y_harmonic, n_fft=self.frame_length, hop_length=self.hop_length))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=self.frame_length)
        
        # Find peak frequency per frame
        f0 = np.zeros(S.shape[1])
        for i in range(S.shape[1]):
            peak_idx = np.argmax(S[:, i])
            f0[i] = freqs[peak_idx]
            
        # Filter out-of-range
        f0[(f0 < self.fmin) | (f0 > self.fmax)] = 0
        
        return f0
    
    def _extract_mfcc(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract MFCC coefficients for timbre analysis.
        
        Returns: (n_mfcc, n_frames) array
        """
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=self.n_mfcc,
            n_mels=self.n_mels,
            hop_length=self.hop_length,
            n_fft=self.frame_length
        )
        return mfcc
    
    def _extract_chroma(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract chroma (pitch class) features.
        
        Returns: (n_chroma, n_frames) array
        """
        chroma = librosa.feature.chroma_cqt(
            y=y,
            sr=sr,
            hop_length=self.hop_length,
            n_chroma=self.n_chroma
        )
        return chroma
    
    def _extract_amplitude(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Extract RMS amplitude envelope.
        
        Returns: (n_frames,) array normalized to [0, 1]
        """
        rms = librosa.feature.rms(
            y=y,
            frame_length=self.frame_length,
            hop_length=self.hop_length
        )[0]
        
        # Normalize to [0, 1]
        if rms.max() > 0:
            rms = rms / rms.max()
            
        return rms
    
    def _extract_spectral_features(self, y: np.ndarray, sr: int) -> Dict:
        """
        Extract spectral characteristics.
        
        Returns dictionary with centroid, bandwidth, rolloff, contrast.
        """
        spectral: Dict[str, np.ndarray] = {}

        # STFT magnitude for derived statistics
        S = np.abs(
            librosa.stft(y=y, n_fft=self.frame_length, hop_length=self.hop_length)
        ).astype(np.float32)
        eps = 1e-10

        # Spectral centroid (brightness)
        spectral['spectral_centroid'] = librosa.feature.spectral_centroid(
            S=S, sr=sr
        )[0]

        # Spectral bandwidth
        spectral['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
            S=S, sr=sr
        )[0]

        # Spectral rolloff
        spectral['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            S=S, sr=sr, roll_percent=0.85
        )[0]

        # Spectral contrast
        spectral['spectral_contrast'] = librosa.feature.spectral_contrast(
            S=S, sr=sr
        )

        # Spectral flatness
        spectral['spectral_flatness'] = librosa.feature.spectral_flatness(S=S)[0]

        # Normalize power spectrum per frame for entropy/skewness/crest
        P = (S ** 2).astype(np.float32)
        P_sum = np.sum(P, axis=0, keepdims=True) + eps
        p = P / P_sum

        # Spectral entropy (normalized to [0,1])
        ent = -np.sum(p * np.log(p + eps), axis=0)
        ent /= np.log(p.shape[0])
        spectral['spectral_entropy'] = ent.astype(np.float32)

        # Spectral crest = max / mean (per frame)
        crest = (np.max(S, axis=0) + eps) / (np.mean(S, axis=0) + eps)
        spectral['spectral_crest'] = crest.astype(np.float32)

        # Spectral skewness (shape of distribution across frequency bins)
        # Use log-power for stability.
        logP = np.log(P + eps)
        skew = scipy.stats.skew(logP, axis=0, bias=False, nan_policy='omit')
        skew = np.nan_to_num(skew, nan=0.0, posinf=0.0, neginf=0.0)
        spectral['spectral_skewness'] = skew.astype(np.float32)

        # Spectral slope: regression of log magnitude vs frequency (per frame)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=self.frame_length).astype(np.float32)
        x = freqs
        x_mean = float(np.mean(x))
        x_var = float(np.mean((x - x_mean) ** 2) + eps)
        logS = np.log(S + eps)
        y_mean = np.mean(logS, axis=0)
        cov = np.mean((x[:, None] - x_mean) * (logS - y_mean[None, :]), axis=0)
        slope = cov / x_var
        spectral['spectral_slope'] = slope.astype(np.float32)

        # Spectral spread (std dev around centroid)
        centroid_hz = spectral['spectral_centroid'].astype(np.float32)
        spread = np.sqrt(
            np.sum(((freqs[:, None] - centroid_hz[None, :]) ** 2) * p, axis=0)
        )
        spectral['spectral_spread'] = spread.astype(np.float32)

        # Dominant frequency band per frame (for color-by-band at emission time)
        band_count = int(max(2, self.band_count))
        # Use log-spaced bands from 50 Hz to Nyquist (fallback to linear if needed)
        nyq = float(sr) / 2.0
        lo_hz = 50.0
        hi_hz = max(lo_hz * 1.01, nyq)
        if hi_hz <= lo_hz * 1.02:
            edges = np.linspace(0.0, nyq, band_count + 1, dtype=np.float32)
        else:
            edges = np.geomspace(lo_hz, hi_hz, band_count + 1).astype(np.float32)
            edges[0] = 0.0
            edges[-1] = nyq

        # Assign each FFT bin to a band
        band_ids = np.digitize(freqs, edges) - 1
        band_ids = np.clip(band_ids, 0, band_count - 1)

        # Energy per band per frame
        band_energy = np.zeros((band_count, P.shape[1]), dtype=np.float32)
        for b in range(band_count):
            mask = band_ids == b
            if np.any(mask):
                band_energy[b] = np.sum(P[mask, :], axis=0)

        dominant_band = np.argmax(band_energy, axis=0).astype(np.int32)
        dominant_band_energy = np.max(band_energy, axis=0)
        dominant_band_energy = (dominant_band_energy / (np.max(dominant_band_energy) + eps)).astype(np.float32)
        spectral['spectral_band_index'] = dominant_band
        spectral['spectral_band_energy'] = dominant_band_energy

        # Dominant frequency (highest-energy bin)
        dom_bin = np.argmax(P, axis=0)
        spectral['spectral_dominant_freq_hz'] = freqs[dom_bin].astype(np.float32)

        # Polyphonic peak tracking (approximate chords/harmonics)
        # We expose top-K peak frequencies + relative magnitudes per frame.
        k = int(max(1, self.max_peaks_per_frame))
        k = int(min(k, P.shape[0]))
        if k >= 2:
            # Get top-k bins per frame (unordered), then sort descending by magnitude.
            top_idx = np.argpartition(P, -k, axis=0)[-k:, :]
            top_mag = np.take_along_axis(P, top_idx, axis=0)
            order = np.argsort(top_mag, axis=0)[::-1, :]
            top_idx = np.take_along_axis(top_idx, order, axis=0)
            top_mag = np.take_along_axis(top_mag, order, axis=0)

            maxP = (np.max(P, axis=0, keepdims=True) + eps).astype(np.float32)
            top_mag_rel = (top_mag / maxP).astype(np.float32)
            top_freq = freqs[top_idx].astype(np.float32)

            # Clamp to pitch range for stability (leave 0 when out of range)
            fmin = float(self.fmin)
            fmax = float(self.fmax)
            out_of_range = (top_freq < fmin) | (top_freq > fmax)
            top_freq = np.where(out_of_range, 0.0, top_freq).astype(np.float32)
            top_mag_rel = np.where(out_of_range, 0.0, top_mag_rel).astype(np.float32)

            for i in range(k):
                spectral[f"peak_freq_hz_{i}"] = top_freq[i]
                spectral[f"peak_mag_rel_{i}"] = top_mag_rel[i]

        # Normalize centroid to [0, 1]
        if spectral['spectral_centroid'].max() > 0:
            spectral['spectral_centroid'] /= sr / 2  # Nyquist normalization

        # Normalize rolloff to [0, 1] (Nyquist)
        if spectral['spectral_rolloff'].max() > 0:
            spectral['spectral_rolloff'] /= sr / 2

        return spectral
    
    def _extract_rhythm_features(self, y: np.ndarray, sr: int) -> Dict:
        """
        Extract rhythm and tempo features.
        
        Returns dictionary with onset strength, tempo, beats.
        """
        rhythm = {}
        
        # Onset strength envelope
        rhythm['onset_strength'] = librosa.onset.onset_strength(
            y=y, sr=sr, hop_length=self.hop_length
        )
        
        # Tempo estimation
        tempo, beats = librosa.beat.beat_track(
            y=y, sr=sr, hop_length=self.hop_length
        )
        rhythm['tempo'] = tempo
        rhythm['beat_frames'] = beats
        
        # Convert beat frames to time
        rhythm['beat_times'] = librosa.frames_to_time(
            beats, sr=sr, hop_length=self.hop_length
        )
        
        # Tempogram (cadence representation)
        rhythm['tempogram'] = librosa.feature.tempogram(
            y=y, sr=sr, hop_length=self.hop_length
        )
        
        return rhythm
    
    def _aggregate_mfcc(self, mfcc: np.ndarray) -> np.ndarray:
        """
        Aggregate MFCC coefficients into single timbre representation per frame.
        
        Uses weighted sum focusing on lower coefficients (more perceptually relevant).
        
        Args:
            mfcc: (n_mfcc, n_frames) array
            
        Returns: (n_frames,) array of timbre values
        """
        # Weight decay for higher coefficients
        weights = np.exp(-np.arange(mfcc.shape[0]) * 0.2)
        weights = weights / weights.sum()
        
        # Weighted sum
        timbre = np.dot(weights, mfcc)
        
        # Normalize to [0, 1]
        timbre = (timbre - timbre.min()) / (timbre.max() - timbre.min() + 1e-8)
        
        return timbre
    
    def extract_feature_windows(self, y: np.ndarray, sr: int, 
                                 window_duration: float = 0.1) -> List[Dict]:
        """
        Extract features in sliding windows for manifold construction.
        
        Args:
            y: Audio waveform
            sr: Sample rate
            window_duration: Window size in seconds (default 100ms)
            
        Returns:
            List of feature dictionaries per window
        """
        window_samples = int(window_duration * sr)
        hop_samples = window_samples // 2  # 50% overlap
        
        windows = []
        for start in range(0, len(y) - window_samples, hop_samples):
            end = start + window_samples
            window_audio = y[start:end]
            
            # Extract features for this window
            window_features = self.extract_all_features(window_audio, sr)
            
            # Add window metadata
            window_features['window_start'] = start / sr
            window_features['window_center'] = (start + window_samples / 2) / sr
            
            # Create feature vector for manifold reduction
            feature_vector = self._create_feature_vector(window_features)
            window_features['feature_vector'] = feature_vector
            
            windows.append(window_features)
            
        return windows
    
    def _create_feature_vector(self, features: Dict) -> np.ndarray:
        """
        Create unified feature vector from extracted features for manifold reduction.
        
        Combines multiple feature dimensions into single vector.
        """
        vectors = []
        
        # MFCC mean
        if 'mfcc_mean' in features:
            vectors.append(features['mfcc_mean'])
        
        # Chroma mean
        if 'chroma' in features:
            chroma_mean = np.mean(features['chroma'], axis=1)
            vectors.append(chroma_mean)
        
        # Pitch statistics
        if 'pitch' in features:
            pitch = features['pitch']
            pitch_stats = np.array([
                np.mean(pitch),
                np.std(pitch),
                np.max(pitch)
            ])
            vectors.append(pitch_stats)
        
        # Amplitude statistics
        if 'amplitude' in features:
            amp = features['amplitude']
            amp_stats = np.array([
                np.mean(amp),
                np.std(amp),
                np.max(amp)
            ])
            vectors.append(amp_stats)
        
        # Spectral centroid mean
        if 'spectral_centroid' in features:
            vectors.append(np.array([np.mean(features['spectral_centroid'])]))
        
        # Concatenate all
        feature_vec = np.concatenate(vectors)
        
        return feature_vec


class AudioPreprocessor:
    """
    Audio preprocessing utilities for noise reduction and normalization.
    """
    
    @staticmethod
    def remove_noise(y: np.ndarray, sr: int, 
                     noise_profile_duration: float = 0.5) -> np.ndarray:
        """
        Simple noise reduction using spectral gating.
        
        Args:
            y: Audio waveform
            sr: Sample rate
            noise_profile_duration: Duration to sample for noise profile (seconds)
            
        Returns:
            Denoised audio
        """
        # Use first section as noise profile
        noise_len = int(noise_profile_duration * sr)
        noise_sample = y[:noise_len]
        
        # Compute noise spectrum
        noise_stft = librosa.stft(noise_sample)
        noise_power = np.mean(np.abs(noise_stft), axis=1, keepdims=True)
        
        # Apply spectral gating to full signal
        y_stft = librosa.stft(y)
        y_power = np.abs(y_stft)
        
        # Gate: suppress frequencies below 2x noise floor
        mask = y_power > (2 * noise_power)
        y_stft_clean = y_stft * mask
        
        # Reconstruct
        y_clean = librosa.istft(y_stft_clean)
        
        return y_clean
    
    @staticmethod
    def normalize_loudness(y: np.ndarray, target_db: float = -20.0) -> np.ndarray:
        """
        Normalize audio to target loudness in dB.
        
        Args:
            y: Audio waveform
            target_db: Target loudness in dB
            
        Returns:
            Normalized audio
        """
        # Compute current RMS
        rms = np.sqrt(np.mean(y**2))
        
        if rms == 0:
            return y
        
        # Convert to dB
        current_db = 20 * np.log10(rms)
        
        # Calculate gain
        gain_db = target_db - current_db
        gain_linear = 10 ** (gain_db / 20)
        
        # Apply gain
        y_normalized = y * gain_linear
        
        # Clip to [-1, 1]
        y_normalized = np.clip(y_normalized, -1.0, 1.0)
        
        return y_normalized
    
    @staticmethod
    def enhance_frequency_range(y: np.ndarray, sr: int,
                                 freq_min: float, freq_max: float,
                                 gain: float = 2.0) -> np.ndarray:
        """
        Enhance specific frequency range (e.g., bird chirps, whale moans).
        
        Args:
            y: Audio waveform
            sr: Sample rate
            freq_min: Minimum frequency to boost (Hz)
            freq_max: Maximum frequency to boost (Hz)
            gain: Amplification factor
            
        Returns:
            Enhanced audio
        """
        # Design bandpass filter
        nyquist = sr / 2
        low = freq_min / nyquist
        high = freq_max / nyquist
        
        b, a = scipy.signal.butter(4, [low, high], btype='band')
        
        # Extract frequency range
        y_band = scipy.signal.filtfilt(b, a, y)
        
        # Amplify and recombine
        y_enhanced = y + (gain - 1) * y_band
        
        # Normalize
        y_enhanced = librosa.util.normalize(y_enhanced)
        
        return y_enhanced
