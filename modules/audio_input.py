"""
Audio Input Module

Handles realtime microphone capture and file-based audio loading.
Supports MP3, WAV, FLAC, and other formats via librosa.
"""

import numpy as np
import sounddevice as sd
import librosa
import queue
import threading
from typing import Callable, Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class RealtimeAudioInput:
    """
    Realtime audio capture from microphone with streaming processing.
    """
    
    def __init__(self, config: Dict, callback: Callable[[np.ndarray, int], None]):
        """
        Initialize realtime audio input.
        
        Args:
            config: Audio configuration dictionary
            callback: Function to call with audio chunks (audio_data, sample_rate)
        """
        self.sample_rate = config['audio']['sample_rate']
        self.buffer_size = config['audio']['buffer_size']
        self.channels = config['audio']['channels']
        self.callback = callback
        
        self.audio_queue = queue.Queue()
        self.stream = None
        self.is_running = False
        self.process_thread = None
        
    def start(self):
        """Start audio capture."""
        if self.is_running:
            return
            
        self.is_running = True
        
        # Start audio stream
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.buffer_size,
            callback=self._audio_callback
        )
        self.stream.start()
        
        # Start processing thread
        self.process_thread = threading.Thread(target=self._process_audio)
        self.process_thread.start()
        
        print(f"🎤 Audio capture started: {self.sample_rate}Hz, buffer={self.buffer_size}")
        
    def stop(self):
        """Stop audio capture."""
        if not self.is_running:
            return
            
        self.is_running = False
        
        if self.stream:
            self.stream.stop()
            self.stream.close()
            
        if self.process_thread:
            self.process_thread.join()
            
        print("🎤 Audio capture stopped")
        
    def _audio_callback(self, indata, frames, time, status):
        """
        Callback for sounddevice stream.
        
        Receives audio chunks and queues for processing.
        """
        if status:
            print(f"Audio input status: {status}")
            
        # Convert to mono if multichannel
        if indata.shape[1] > 1:
            audio_data = np.mean(indata, axis=1)
        else:
            audio_data = indata[:, 0]
            
        # Queue for processing
        self.audio_queue.put(audio_data.copy())
        
    def _process_audio(self):
        """
        Processing thread that pulls from queue and calls user callback.
        """
        while self.is_running:
            try:
                # Get audio chunk (timeout to allow checking is_running)
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # Call user callback
                self.callback(audio_chunk, self.sample_rate)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error processing audio: {e}")
                
    def get_device_info(self) -> Dict:
        """Get information about available audio devices."""
        devices = sd.query_devices()
        return {
            'devices': devices,
            'default_input': sd.query_devices(kind='input'),
            'default_output': sd.query_devices(kind='output')
        }


class FileAudioLoader:
    """
    Load and process audio from files (MP3, WAV, FLAC, etc.).
    """
    
    def __init__(self, config: Dict):
        """
        Initialize file loader.
        
        Args:
            config: Audio configuration dictionary
        """
        self.sample_rate = config['audio']['sample_rate']
        self.channels = config['audio']['channels']
        
    def load_audio(self, filepath: str, 
                   offset: float = 0.0, 
                   duration: Optional[float] = None) -> tuple[np.ndarray, int]:
        """
        Load audio file.
        
        Args:
            filepath: Path to audio file
            offset: Start time in seconds
            duration: Duration to load in seconds (None = full file)
            
        Returns:
            Tuple of (audio_data, sample_rate)
        """
        try:
            # Load with librosa (handles many formats)
            y, sr = librosa.load(
                filepath,
                sr=self.sample_rate,
                mono=(self.channels == 1),
                offset=offset,
                duration=duration
            )
            
            print(f"📂 Loaded: {filepath}")
            print(f"   Duration: {len(y)/sr:.2f}s, Sample rate: {sr}Hz")
            
            return y, sr
            
        except Exception as e:
            raise RuntimeError(f"Failed to load audio file {filepath}: {e}")
            
    def load_audio_chunks(self, filepath: str, 
                          chunk_duration: float = 1.0) -> list[np.ndarray]:
        """
        Load audio in chunks for streaming-like processing.
        
        Args:
            filepath: Path to audio file
            chunk_duration: Duration of each chunk in seconds
            
        Returns:
            List of audio chunks
        """
        # Get total duration
        duration = librosa.get_duration(path=filepath)
        
        chunks = []
        offset = 0.0
        
        while offset < duration:
            # Load chunk
            y, sr = self.load_audio(filepath, offset=offset, duration=chunk_duration)
            chunks.append(y)
            offset += chunk_duration
            
        return chunks
    
    def get_audio_info(self, filepath: str) -> Dict:
        """
        Get metadata about audio file without loading full content.
        
        Args:
            filepath: Path to audio file
            
        Returns:
            Dictionary with duration, sample_rate, channels
        """
        try:
            duration = librosa.get_duration(path=filepath)
            
            # Load tiny segment to get SR
            y_sample, sr = librosa.load(filepath, duration=0.1)
            
            return {
                'duration': duration,
                'sample_rate': sr,
                'filepath': filepath
            }
            
        except Exception as e:
            raise RuntimeError(f"Failed to get audio info for {filepath}: {e}")


class AudioBufferManager:
    """
    Manages circular audio buffer for realtime visualization with history.
    """
    
    def __init__(self, buffer_duration: float, sample_rate: int):
        """
        Initialize buffer manager.
        
        Args:
            buffer_duration: Duration of audio history to maintain (seconds)
            sample_rate: Audio sample rate
        """
        self.buffer_duration = buffer_duration
        self.sample_rate = sample_rate
        self.buffer_size = int(buffer_duration * sample_rate)
        
        # Circular buffer
        self.buffer = np.zeros(self.buffer_size, dtype=np.float32)
        self.write_pos = 0
        self.total_samples = 0
        
    def add_audio(self, audio_chunk: np.ndarray):
        """
        Add audio chunk to circular buffer.
        
        Args:
            audio_chunk: Audio samples to add
        """
        chunk_len = len(audio_chunk)
        
        # Handle wraparound
        if self.write_pos + chunk_len <= self.buffer_size:
            # No wrap
            self.buffer[self.write_pos:self.write_pos + chunk_len] = audio_chunk
        else:
            # Wrap around
            first_part = self.buffer_size - self.write_pos
            self.buffer[self.write_pos:] = audio_chunk[:first_part]
            self.buffer[:chunk_len - first_part] = audio_chunk[first_part:]
            
        # Update position
        self.write_pos = (self.write_pos + chunk_len) % self.buffer_size
        self.total_samples += chunk_len
        
    def get_buffer(self, duration: Optional[float] = None) -> np.ndarray:
        """
        Get audio from buffer.
        
        Args:
            duration: Duration to retrieve (seconds). None = full buffer.
            
        Returns:
            Audio samples in chronological order
        """
        if duration is None:
            num_samples = min(self.total_samples, self.buffer_size)
        else:
            num_samples = min(int(duration * self.sample_rate), self.buffer_size)
            
        if self.total_samples < self.buffer_size:
            # Haven't wrapped yet
            return self.buffer[:num_samples].copy()
        else:
            # Wrapped - reconstruct chronological order
            result = np.zeros(num_samples, dtype=np.float32)
            start_pos = (self.write_pos - num_samples) % self.buffer_size
            
            if start_pos + num_samples <= self.buffer_size:
                # No wrap in read
                result = self.buffer[start_pos:start_pos + num_samples].copy()
            else:
                # Wrap in read
                first_part = self.buffer_size - start_pos
                result[:first_part] = self.buffer[start_pos:]
                result[first_part:] = self.buffer[:num_samples - first_part]
                
            return result
    
    def get_latest(self, duration: float) -> np.ndarray:
        """
        Get most recent audio of specified duration.
        
        Args:
            duration: Duration in seconds
            
        Returns:
            Latest audio samples
        """
        return self.get_buffer(duration)
    
    def clear(self):
        """Clear buffer."""
        self.buffer.fill(0)
        self.write_pos = 0
        self.total_samples = 0
