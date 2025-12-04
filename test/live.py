import numpy as np
import sounddevice as sd
import sys
from collections import deque
import time

# ----------------- Configuration -----------------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FRAME_SIZE = 8192
HOP_SIZE = 2048
PITCH_MIN = 80
PITCH_MAX = 1000

# Circular buffer for audio
audio_buffer = None

# ----------------- Frequency to Note -----------------
def hz_to_note(freq):
    """Convert frequency in Hz to musical note name."""
    if freq is None or freq <= 0:
        return None, None, None
    n = int(round(12 * np.log2(freq / 440.0) + 69))
    note = NOTE_NAMES[n % 12]
    octave = n // 12 - 1
    cents = 1200 * np.log2(freq / (440 * 2**((n-69)/12)))
    return f"{note}{octave}", freq, cents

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

# ----------------- Audio Callback -----------------
def audio_callback(indata, frames, time_info, status):
    """Called by sounddevice for each audio block."""
    if status:
        print(f"Status: {status}", file=sys.stderr)
    
    # Add new audio to buffer
    audio_buffer.extend(indata[:, 0])

# ----------------- Main Real-Time Loop -----------------
def run_realtime_tuner(sample_rate):
    """Run real-time pitch detection from microphone."""
    global audio_buffer
    audio_buffer = deque(maxlen=FRAME_SIZE)
    
    print("=" * 50)
    print("REAL-TIME GUITAR TUNER")
    print("=" * 50)
    print(f"Using sample rate: {sample_rate} Hz")
    print("Listening to microphone...")
    print("Press Ctrl+C to stop")
    print("-" * 50)
    
    try:
        # Start audio stream
        with sd.InputStream(
            channels=1,
            samplerate=sample_rate,
            blocksize=HOP_SIZE,
            callback=audio_callback
        ):
            last_update = time.time()
            
            while True:
                # Wait for buffer to fill
                if len(audio_buffer) < FRAME_SIZE:
                    time.sleep(0.01)
                    continue
                
                # Throttle updates (update every 0.1 seconds)
                now = time.time()
                if now - last_update < 0.1:
                    time.sleep(0.01)
                    continue
                
                last_update = now
                
                # Get frame from buffer
                frame = np.array(list(audio_buffer))
                
                # Skip quiet frames
                if np.max(np.abs(frame)) < 0.02:
                    print("\r" + " " * 70 + "\r", end="", flush=True)
                    print("Waiting for sound...", end="", flush=True)
                    continue
                
                # Detect pitch using YIN
                freq = yin_pitch(frame, sample_rate)
                
                if freq is not None:
                    note, hz, cents = hz_to_note(freq)
                    
                    if note:
                        # Visual tuning indicator
                        tuning_bar = ""
                        if cents < -10:
                            tuning_bar = "<<<< TOO FLAT"
                        elif cents < -5:
                            tuning_bar = "<< flat"
                        elif cents > 10:
                            tuning_bar = "TOO SHARP >>>>"
                        elif cents > 5:
                            tuning_bar = "sharp >>"
                        else:
                            tuning_bar = "✓ IN TUNE ✓"
                        
                        # Clear line and print
                        print("\r" + " " * 70 + "\r", end="", flush=True)
                        print(f"Note: {note:4s} | {hz:6.2f} Hz | {cents:+5.0f} cents | {tuning_bar}", 
                              end="", flush=True)
                else:
                    print("\r" + " " * 70 + "\r", end="", flush=True)
                    print("No pitch detected...", end="", flush=True)
    
    except KeyboardInterrupt:
        print("\n" + "-" * 50)
        print("Tuner stopped.")
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)

# ----------------- Main -----------------
if __name__ == "__main__":
    print("\nMake sure your microphone is connected and working!")
    print("Available audio devices:")
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            print(f"  {i}: {dev['name']} ({dev['max_input_channels']} in, default SR: {dev['default_samplerate']} Hz)")
    
    # Let user choose device
    print("\nWhich device for input? (press Enter for default)")
    choice = input("Device number: ").strip()
    
    selected_device = None
    if choice:
        try:
            device_id = int(choice)
            selected_device = devices[device_id]
            sd.default.device = device_id
            print(f"Using device {device_id}: {selected_device['name']}")
        except:
            print("Invalid choice, using default")
            selected_device = devices[sd.default.device[0]]
    else:
        selected_device = devices[sd.default.device[0]]
    
    # Use device's default sample rate
    sample_rate = int(selected_device['default_samplerate'])
    
    print()
    run_realtime_tuner(sample_rate)