import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks
from pydub import AudioSegment
import sys
import os

# ----------------- Configuration -----------------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FRAME_SIZE = 8192  # Increased for better low-frequency resolution
PITCH_MIN = 80     # Lower minimum for guitar (low E = 82 Hz)
PITCH_MAX = 1000   # Reduced max to avoid harmonics

# ----------------- Frequency to Note -----------------
def hz_to_note(freq):
    """Convert frequency in Hz to musical note name."""
    if freq is None or freq <= 0:
        return "Unknown"
    n = int(round(12 * np.log2(freq / 440.0) + 69))
    note = NOTE_NAMES[n % 12]
    octave = n // 12 - 1
    cents = 1200 * np.log2(freq / (440 * 2**((n-69)/12)))
    return f"{note}{octave} ({freq:.2f} Hz, {cents:+.0f} cents)"

# ----------------- Load Audio File -----------------
def load_audio(filename):
    """
    Load audio file (supports .wav, .mp3, .flac, etc.)
    
    Args:
        filename: path to audio file
    
    Returns:
        tuple: (sample_rate, audio_data as numpy array)
    """
    ext = os.path.splitext(filename)[1].lower()
    
    if ext == '.wav':
        # Load WAV directly
        sample_rate, audio_data = wavfile.read(filename)
    else:
        # Use pydub for other formats (mp3, flac, etc.)
        audio = AudioSegment.from_file(filename)
        audio = audio.set_channels(1)  # Convert to mono
        sample_rate = audio.frame_rate
        
        # Convert to numpy array
        audio_data = np.array(audio.get_array_of_samples(), dtype=np.float32)
        
        # Normalize based on sample width
        if audio.sample_width == 2:  # 16-bit
            audio_data = audio_data / 32768.0
        elif audio.sample_width == 4:  # 32-bit
            audio_data = audio_data / 2147483648.0
    
    return sample_rate, audio_data

# ----------------- YIN Algorithm -----------------
def yin_pitch(frame, sample_rate, threshold=0.1):
    """
    YIN algorithm for fundamental frequency detection.
    More accurate than autocorrelation for musical instruments.
    """
    # Step 1: Difference function
    tau_max = len(frame) // 2
    diff = np.zeros(tau_max)
    
    for tau in range(1, tau_max):
        diff[tau] = np.sum((frame[:-tau] - frame[tau:]) ** 2)
    
    # Step 2: Cumulative mean normalized difference
    cmnd = np.ones(tau_max)
    cmnd[0] = 1
    
    for tau in range(1, tau_max):
        if diff[:tau].sum() != 0:
            cmnd[tau] = diff[tau] / (diff[:tau].sum() / tau)
        else:
            cmnd[tau] = 1
    
    # Step 3: Absolute threshold
    tau_min = int(sample_rate / PITCH_MAX)
    tau_max_limit = int(sample_rate / PITCH_MIN)
    
    # Find first minimum below threshold
    tau = tau_min
    while tau < tau_max_limit:
        if cmnd[tau] < threshold:
            while tau + 1 < tau_max_limit and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            break
        tau += 1
    
    if tau >= tau_max_limit:
        return None
    
    # Step 4: Parabolic interpolation for better accuracy
    if tau > 0 and tau < len(cmnd) - 1:
        alpha = cmnd[tau - 1]
        beta = cmnd[tau]
        gamma = cmnd[tau + 1]
        peak = tau + (alpha - gamma) / (2 * (2 * beta - gamma - alpha))
    else:
        peak = tau
    
    freq = sample_rate / peak
    return freq if PITCH_MIN <= freq <= PITCH_MAX else None

# ----------------- Analyze Multiple Frames -----------------
def analyze_audio_file(filename):
    """
    Analyze entire audio file and determine the most common note.
    
    Args:
        filename: path to audio file (.wav, .mp3, .flac, etc.)
    
    Returns:
        Most common note detected
    """
    try:
        sample_rate, audio_data = load_audio(filename)
    except Exception as e:
        print(f"Error reading file: {e}")
        return None
    
    # Convert to mono if stereo
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)
    
    # Normalize
    audio_data = audio_data.astype(np.float32)
    audio_data = audio_data / (np.max(np.abs(audio_data)) + 1e-10)
    
    # Analyze overlapping frames with YIN algorithm
    hop_size = FRAME_SIZE // 4
    frequencies = []
    
    for start in range(0, len(audio_data) - FRAME_SIZE, hop_size):
        frame = audio_data[start:start + FRAME_SIZE]
        
        # Skip quiet frames
        if np.max(np.abs(frame)) < 0.02:
            continue
        
        # Use YIN for fundamental frequency
        freq = yin_pitch(frame, sample_rate)
        
        if freq is not None:
            frequencies.append(freq)
    
    if not frequencies:
        return "No pitch detected"
    
    # Use median of the middle 50% of frequencies (removes outliers)
    frequencies = sorted(frequencies)
    q1 = len(frequencies) // 4
    q3 = 3 * len(frequencies) // 4
    middle_freqs = frequencies[q1:q3]
    
    if not middle_freqs:
        median_freq = np.median(frequencies)
    else:
        median_freq = np.median(middle_freqs)
    
    return hz_to_note(median_freq)

# ----------------- Main -----------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python logic.py <audio_file>")
        print("\nSupported formats: .wav, .mp3, .flac, .ogg, .m4a")
        print("\nExample:")
        print("  python logic.py test.wav")
        print("  python logic.py song.mp3")
        sys.exit(1)
    
    filename = sys.argv[1]
    
    if not os.path.exists(filename):
        print(f"Error: File '{filename}' not found")
        sys.exit(1)
    
    print(f"Analyzing: {filename}")
    print("-" * 40)
    
    result = analyze_audio_file(filename)
    print(f"Detected Note: {result}")