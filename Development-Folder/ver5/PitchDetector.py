import numpy as np
import sounddevice as sd
import sys
from collections import deque
import time
import tkinter as tk
from tkinter import ttk, filedialog
import threading
from scipy import signal
from scipy.io import wavfile
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import subprocess

try:
    subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    print("FFmpeg is available")
except (subprocess.CalledProcessError, FileNotFoundError):
    print("FFmpeg not found in PATH")

# For audio file support
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    print("Warning: pydub not available. Only WAV files will be supported.")
    print("Install with: pip install pydub audioloop-lts")

# ----------------- Configuration -----------------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FRAME_SIZE = 4096
HOP_SIZE = 1024
PITCH_MIN = 80      
PITCH_MAX = 1000

# Circular buffer for audio
audio_buffer = None
is_running = False

# File playback
file_audio_data = None
file_sample_rate = None
file_position = 0
playback_mode = "live"  # "live" or "file"

# Pitch history for median filtering
pitch_history = deque(maxlen=3)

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

# ----------------- Audio File Loading -----------------
def load_audio_file(filepath):
    """Load audio file and convert to mono float32 array."""
    try:
        # Try loading as WAV first
        if filepath.lower().endswith('.wav'):
            sample_rate, data = wavfile.read(filepath)
            
            # Convert to float32
            if data.dtype == np.int16:
                data = data.astype(np.float32) / 32768.0
            elif data.dtype == np.int32:
                data = data.astype(np.float32) / 2147483648.0
            elif data.dtype == np.uint8:
                data = (data.astype(np.float32) - 128) / 128.0
            
            # Convert to mono if stereo
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
            
            return data, sample_rate
        
        # Try using pydub for other formats
        elif PYDUB_AVAILABLE:
            audio = AudioSegment.from_file(filepath)
            
            # Convert to mono
            if audio.channels > 1:
                audio = audio.set_channels(1)
            
            # Convert to numpy array
            samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
            
            # Normalize based on sample width
            if audio.sample_width == 2:  # 16-bit
                samples = samples / 32768.0
            elif audio.sample_width == 4:  # 32-bit
                samples = samples / 2147483648.0
            
            return samples, audio.frame_rate
        
        else:
            raise ValueError("Unsupported file format. Install pydub for MP3/other formats.")
    
    except Exception as e:
        raise Exception(f"Error loading audio file: {str(e)}")

# ----------------- YIN Algorithm -----------------
def yin_pitch(frame, sample_rate, threshold=0.15):
    """YIN algorithm for fundamental frequency detection."""
    window = np.hanning(len(frame))
    frame = frame * window
    
    tau_max = len(frame) // 2
    diff = np.zeros(tau_max)
    
    # Step 1: Difference function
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
    
    # Step 3: Find first minimum below threshold
    tau_min = int(sample_rate / PITCH_MAX)
    tau_max_limit = int(sample_rate / PITCH_MIN)
    
    if tau_max_limit >= len(cmnd):
        tau_max_limit = len(cmnd) - 1
    
    tau = tau_min
    
    while tau < tau_max_limit:
        if cmnd[tau] < threshold:
            if tau > 0 and tau < len(cmnd) - 1:
                if cmnd[tau] <= cmnd[tau - 1] and cmnd[tau] <= cmnd[tau + 1]:
                    break
        tau += 1
    
    if tau >= tau_max_limit:
        tau = tau_min + np.argmin(cmnd[tau_min:tau_max_limit])
    
    # Step 4: Parabolic interpolation
    if tau > 0 and tau < len(cmnd) - 1:
        alpha = cmnd[tau - 1]
        beta = cmnd[tau]
        gamma = cmnd[tau + 1]
        
        denominator = 2 * beta - gamma - alpha
        if abs(denominator) > 1e-10:
            peak = tau + (alpha - gamma) / (2 * denominator)
        else:
            peak = tau
    else:
        peak = tau
    
    freq = sample_rate / peak
    
    if PITCH_MIN <= freq <= PITCH_MAX:
        return freq, cmnd
    
    return None, cmnd

# ----------------- FFT Pitch Detection -----------------
def fft_pitch(frame, sample_rate):
    """FFT-based pitch detection."""
    window = np.hanning(len(frame))
    frame = frame * window
    
    # Compute FFT
    fft = np.fft.rfft(frame)
    magnitude = np.abs(fft)
    freqs = np.fft.rfftfreq(len(frame), 1/sample_rate)
    
    # Find peak in valid frequency range
    valid_indices = np.where((freqs >= PITCH_MIN) & (freqs <= PITCH_MAX))[0]
    
    if len(valid_indices) == 0:
        return None, freqs, magnitude
    
    peak_idx = valid_indices[np.argmax(magnitude[valid_indices])]
    freq = freqs[peak_idx]
    
    return freq, freqs, magnitude

def fft_peak_spacing_pitch(frame, sample_rate):
    """
    Estimate fundamental frequency by measuring spacing
    between harmonic peaks in the FFT magnitude spectrum.
    """
    window = np.hanning(len(frame))
    frame = frame * window

    fft = np.fft.rfft(frame)
    magnitude = np.abs(fft)
    freqs = np.fft.rfftfreq(len(frame), 1 / sample_rate)

    # Limit to harmonic-rich range
    valid = np.where((freqs >= PITCH_MIN) & (freqs <= PITCH_MAX * 4))[0]
    if len(valid) < 2:
        return None

    magnitude = magnitude[valid]
    freqs = freqs[valid]

    # Find spectral peaks
    peaks, _ = signal.find_peaks(
        magnitude,
        height=np.max(magnitude) * 0.2,
        distance=5
    )

    if len(peaks) < 2:
        return None

    peak_freqs = freqs[peaks]

    # Differences between adjacent harmonics
    diffs = np.diff(peak_freqs)
    diffs = diffs[(diffs >= PITCH_MIN) & (diffs <= PITCH_MAX)]

    if len(diffs) == 0:
        return None

    return np.median(diffs)
def median_filter_pitch(freq):
    """Apply median filtering to stabilize pitch detection."""
    if freq is None:
        if len(pitch_history) > 0:
            return np.median(list(pitch_history))
        return None
    
    pitch_history.append(freq)
    
    if len(pitch_history) < 2:
        return freq
    
    return np.median(list(pitch_history))

# ----------------- Audio Callback -----------------
def audio_callback(indata, frames, time_info, status):
    """Called by sounddevice for each audio block."""
    if status:
        print(f"Status: {status}", file=sys.stderr)
    audio_buffer.extend(indata[:, 0])

# ----------------- GUI Application -----------------
class GuitarTunerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Pitch Detector with Algorithm Comparison")
        self.root.geometry("1200x800")
        self.root.configure(bg="#1e1e1e")
        
        self.sample_rate = 44100
        self.stream = None
        
        # Create GUI elements
        self.create_widgets()
        
        # Start with device selection
        self.populate_devices()
        
    def create_widgets(self):
        # Main container
        main_container = tk.Frame(self.root, bg="#1e1e1e")
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left panel - Controls and Display
        left_panel = tk.Frame(main_container, bg="#1e1e1e", width=400)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        
        # Title
        title = tk.Label(left_panel, text="S&S Final Project", 
                        font=("Arial", 20, "bold"), 
                        bg="#1e1e1e", fg="#00ff00")
        title.pack(pady=10)
        
        # Mode selection
        mode_frame = tk.Frame(left_panel, bg="#1e1e1e")
        mode_frame.pack(pady=10)
        
        tk.Label(mode_frame, text="Mode:", 
                font=("Arial", 10, "bold"), bg="#1e1e1e", fg="white").pack(anchor=tk.W)
        
        mode_btn_frame = tk.Frame(mode_frame, bg="#1e1e1e")
        mode_btn_frame.pack(pady=5)
        
        self.live_mode_btn = tk.Button(mode_btn_frame, text="Live Input", 
                                       command=self.switch_to_live,
                                       font=("Arial", 9),
                                       bg="#00aa00", fg="white",
                                       width=12)
        self.live_mode_btn.pack(side=tk.LEFT, padx=2)
        
        self.file_mode_btn = tk.Button(mode_btn_frame, text="Audio File", 
                                       command=self.switch_to_file,
                                       font=("Arial", 9),
                                       bg="#555555", fg="white",
                                       width=12)
        self.file_mode_btn.pack(side=tk.LEFT, padx=2)
        
        # Device selection (for live mode)
        self.device_frame = tk.Frame(left_panel, bg="#1e1e1e")
        self.device_frame.pack(pady=10)
        
        tk.Label(self.device_frame, text="Audio Input:", 
                font=("Arial", 10), bg="#1e1e1e", fg="white").pack(anchor=tk.W)
        
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(self.device_frame, textvariable=self.device_var, 
                                        width=35, state="readonly")
        self.device_combo.pack(pady=5)
        
        # File selection (for file mode)
        self.file_frame = tk.Frame(left_panel, bg="#1e1e1e")
        
        tk.Label(self.file_frame, text="Audio File:", 
                font=("Arial", 10), bg="#1e1e1e", fg="white").pack(anchor=tk.W)
        
        file_btn_frame = tk.Frame(self.file_frame, bg="#1e1e1e")
        file_btn_frame.pack(pady=5)
        
        self.load_file_btn = tk.Button(file_btn_frame, text="Load File", 
                                       command=self.load_file,
                                       font=("Arial", 9),
                                       bg="#0066aa", fg="white",
                                       width=12)
        self.load_file_btn.pack(side=tk.LEFT, padx=2)
        
        self.file_label = tk.Label(self.file_frame, text="No file loaded", 
                                   font=("Arial", 8),
                                   bg="#1e1e1e", fg="#888888")
        self.file_label.pack(pady=2)
        
        # Start/Stop button
        self.start_button = tk.Button(left_panel, text="START DETECTOR", 
                                      command=self.toggle_tuner,
                                      font=("Arial", 12, "bold"),
                                      bg="#00aa00", fg="white",
                                      activebackground="#00ff00",
                                      width=20, height=2)
        self.start_button.pack(pady=15)
        
        # Display frame
        display_frame = tk.Frame(left_panel, bg="#2a2a2a", relief=tk.RAISED, borderwidth=2)
        display_frame.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        # Note display
        self.note_label = tk.Label(display_frame, text="--", 
                                   font=("Arial", 42, "bold"),
                                   bg="#2a2a2a", fg="#00ffff")
        self.note_label.pack(pady=10)
        
        # Frequency displays
        freq_frame = tk.Frame(display_frame, bg="#2a2a2a")
        freq_frame.pack(pady=5)
        
        tk.Label(freq_frame, text="YIN:", font=("Arial", 10, "bold"),
                bg="#2a2a2a", fg="#ffaa00").grid(row=0, column=0, sticky=tk.W, padx=5)
        self.yin_freq_label = tk.Label(freq_frame, text="--- Hz", 
                                       font=("Arial", 10),
                                       bg="#2a2a2a", fg="white")
        self.yin_freq_label.grid(row=0, column=1, sticky=tk.W)
        
        tk.Label(freq_frame, text="FFT:", font=("Arial", 10, "bold"),
                bg="#2a2a2a", fg="#00aaff").grid(row=1, column=0, sticky=tk.W, padx=5)
        self.fft_freq_label = tk.Label(freq_frame, text="--- Hz", 
                                       font=("Arial", 10),
                                       bg="#2a2a2a", fg="white")
        self.fft_freq_label.grid(row=1, column=1, sticky=tk.W)
        
        # Cents display
        self.cents_label = tk.Label(display_frame, text="0 cents", 
                                    font=("Arial", 12),
                                    bg="#2a2a2a", fg="white")
        self.cents_label.pack(pady=5)
        
        # Status
        self.status_label = tk.Label(left_panel, text="Select mode and click START", 
                                     font=("Arial", 9),
                                     bg="#1e1e1e", fg="#888888")
        self.status_label.pack(pady=5)
        
        # Right panel - Graphs
        right_panel = tk.Frame(main_container, bg="#2a2a2a")
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create matplotlib figure
        self.fig = Figure(figsize=(8, 8), facecolor='#2a2a2a')
        
        # Time domain plot
        self.ax_time = self.fig.add_subplot(4, 1, 1)
        self.ax_time.set_facecolor('#1e1e1e')
        self.ax_time.set_title('Time Domain', color='white', fontsize=10)
        self.ax_time.set_ylabel('Amplitude', color='white', fontsize=8)
        self.ax_time.tick_params(colors='white', labelsize=7)
        
        # Magnitude spectrum (FFT)
        self.ax_fft = self.fig.add_subplot(4, 1, 2)
        self.ax_fft.set_facecolor('#1e1e1e')
        self.ax_fft.set_title('FFT Magnitude Spectrum', color='white', fontsize=10)
        self.ax_fft.set_ylabel('Magnitude', color='white', fontsize=8)
        self.ax_fft.tick_params(colors='white', labelsize=7)
        
        # YIN difference function
        self.ax_yin = self.fig.add_subplot(4, 1, 3)
        self.ax_yin.set_facecolor('#1e1e1e')
        self.ax_yin.set_title('YIN Cumulative Mean Normalized Difference', color='white', fontsize=10)
        self.ax_yin.set_ylabel('CMND', color='white', fontsize=8)
        self.ax_yin.tick_params(colors='white', labelsize=7)
        
        # Autocorrelation
        self.ax_autocorr = self.fig.add_subplot(4, 1, 4)
        self.ax_autocorr.set_facecolor('#1e1e1e')
        self.ax_autocorr.set_title('Autocorrelation', color='white', fontsize=10)
        self.ax_autocorr.set_ylabel('Correlation', color='white', fontsize=8)
        self.ax_autocorr.set_xlabel('Lag', color='white', fontsize=8)
        self.ax_autocorr.tick_params(colors='white', labelsize=7)
        
        self.fig.tight_layout( h_pad=2.0)
        
        # Embed in tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
    def populate_devices(self):
        devices = sd.query_devices()
        self.input_devices = []
        
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                self.input_devices.append((i, dev))
        
        device_names = [f"{i}: {dev['name']}" for i, dev in self.input_devices]
        self.device_combo['values'] = device_names
        
        if self.input_devices:
            self.device_combo.current(0)
    
    def switch_to_live(self):
        global playback_mode
        playback_mode = "live"
        self.live_mode_btn.config(bg="#00aa00")
        self.file_mode_btn.config(bg="#555555")
        self.device_frame.pack(pady=10)
        self.file_frame.pack_forget()
        self.status_label.config(text="Live mode selected")
    
    def switch_to_file(self):
        global playback_mode
        playback_mode = "file"
        self.file_mode_btn.config(bg="#00aa00")
        self.live_mode_btn.config(bg="#555555")
        self.file_frame.pack(pady=10)
        self.device_frame.pack_forget()
        self.status_label.config(text="File mode selected")
    
    def load_file(self):
        global file_audio_data, file_sample_rate, file_position
        
        filetypes = [
            ("Audio Files", "*.wav *.mp3 *.ogg *.flac *.m4a"),
            ("WAV files", "*.wav"),
            ("MP3 files", "*.mp3"),
            ("All files", "*.*")
        ]
        
        filepath = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=filetypes
        )
        
        if filepath:
            try:
                file_audio_data, file_sample_rate = load_audio_file(filepath)
                file_position = 0
                
                filename = filepath.split('/')[-1]
                duration = len(file_audio_data) / file_sample_rate
                self.file_label.config(
                    text=f"{filename}\n{duration:.1f}s @ {file_sample_rate}Hz",
                    fg="white"
                )
                self.status_label.config(
                    text=f"Loaded: {filename}",
                    fg="#00ff00"
                )
            except Exception as e:
                self.status_label.config(
                    text=f"Error loading file: {str(e)}",
                    fg="#ff0000"
                )
    
    def toggle_tuner(self):
        global is_running, audio_buffer, pitch_history
        
        if not is_running:
            if playback_mode == "live":
                # Live mode
                selected_idx = self.device_combo.current()
                if selected_idx < 0:
                    self.status_label.config(text="Please select an audio device")
                    return
                
                device_id, device = self.input_devices[selected_idx]
                self.sample_rate = int(device['default_samplerate'])
                
                audio_buffer = deque(maxlen=FRAME_SIZE)
                pitch_history.clear()
                is_running = True
                
                try:
                    self.stream = sd.InputStream(
                        device=device_id,
                        channels=1,
                        samplerate=self.sample_rate,
                        blocksize=HOP_SIZE,
                        callback=audio_callback
                    )
                    self.stream.start()
                    
                    self.start_button.config(text="STOP DETECTOR", bg="#aa0000", activebackground="#ff0000")
                    self.device_combo.config(state="disabled")
                    self.live_mode_btn.config(state="disabled")
                    self.file_mode_btn.config(state="disabled")
                    self.status_label.config(text="Listening...", fg="#00ff00")
                    
                    self.processing_thread = threading.Thread(target=self.process_audio, daemon=True)
                    self.processing_thread.start()
                    
                except Exception as e:
                    is_running = False
                    self.status_label.config(text=f"Error: {e}", fg="#ff0000")
            
            else:
                # File mode
                if file_audio_data is None:
                    self.status_label.config(text="Please load an audio file first")
                    return
                
                global file_position
                file_position = 0
                self.sample_rate = file_sample_rate
                pitch_history.clear()
                is_running = True
                
                self.start_button.config(text="STOP DETECTOR", bg="#aa0000", activebackground="#ff0000")
                self.load_file_btn.config(state="disabled")
                self.live_mode_btn.config(state="disabled")
                self.file_mode_btn.config(state="disabled")
                self.status_label.config(text="Processing file...", fg="#00ff00")
                
                self.processing_thread = threading.Thread(target=self.process_file_audio, daemon=True)
                self.processing_thread.start()
        
        else:
            # Stop detector
            is_running = False
            if self.stream:
                self.stream.stop()
                self.stream.close()
            
            self.start_button.config(text="START DETECTOR", bg="#00aa00", activebackground="#00ff00")
            self.device_combo.config(state="readonly")
            self.load_file_btn.config(state="normal")
            self.live_mode_btn.config(state="normal")
            self.file_mode_btn.config(state="normal")
            self.status_label.config(text="Stopped", fg="#888888")
            self.reset_display()
    
    @staticmethod
    def fft_true_pitch(frame, sample_rate, max_harmonics=5):
        """
        FFT pitch detection using Harmonic Product Spectrum (HPS)
        to suppress harmonics and reveal the fundamental.
        """
        window = np.hanning(len(frame))
        frame = frame * window

        fft = np.fft.rfft(frame)
        magnitude = np.abs(fft)
        freqs = np.fft.rfftfreq(len(frame), 1 / sample_rate)

        # Limit frequency range
        valid = np.where((freqs >= PITCH_MIN) & (freqs <= PITCH_MAX))[0]
        if len(valid) == 0:
            return None

        hps = magnitude.copy()

        for h in range(2, max_harmonics + 1):
            decimated = magnitude[::h]
            hps[:len(decimated)] *= decimated

        peak_idx = np.argmax(hps[valid])
        true_idx = valid[peak_idx]

        return freqs[true_idx]
    

    def process_audio(self):
        """Process live audio input."""
        last_update = time.time()
        
        while is_running:
            if len(audio_buffer) < FRAME_SIZE:
                time.sleep(0.01)
                continue
            
            now = time.time()
            if now - last_update < 0.05:
                time.sleep(0.01)
                continue
            
            last_update = now
            
            frame = np.array(list(audio_buffer))
            
            if np.max(np.abs(frame)) < 0.001:
                self.root.after(0, self.update_display, None, None, None, None, frame, None, None, None)
                continue
            
            # Detect pitch using both methods
            yin_freq, yin_cmnd = yin_pitch(frame, self.sample_rate)
            fft_freq, fft_freqs, fft_magnitude = fft_pitch(frame, self.sample_rate)
            fft_true = self.fft_true_pitch(frame, self.sample_rate)
            fft_spacing = fft_peak_spacing_pitch(frame, self.sample_rate)


            if yin_freq and fft_freq:
                freq_diff = abs(yin_freq - fft_freq)
                if freq_diff > 20:
                    ratio = fft_freq / yin_freq
                    if 1.9 < ratio < 2.1 or 2.9 < ratio < 3.1:
                        print(f"⚠️ FFT picked harmonic ({fft_freq:.1f} Hz, {ratio:.1f}x)")
                        print(f"✅ YIN found fundamental ({yin_freq:.1f} Hz)")
                        
            # Compute autocorrelation
            autocorr = np.correlate(frame, frame, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            autocorr = autocorr / autocorr[0] if autocorr[0] != 0 else autocorr
            
            # Use YIN for primary detection
            # Hybrid truth logic
            candidates = []

            if yin_freq:
                candidates.append(yin_freq)

            if fft_true:
                candidates.append(fft_true)

            if fft_spacing:
                candidates.append(fft_spacing)

            if len(candidates) >= 2:
                final_freq = np.median(candidates)
            elif len(candidates) == 1:
                final_freq = candidates[0]
            else:
                final_freq = None

            freq_filtered = median_filter_pitch(final_freq)

            
            if freq_filtered is not None:
                note, hz, cents = hz_to_note(freq_filtered)
                self.root.after(0, self.update_display, note, hz, cents, 
                              yin_freq, frame, yin_cmnd, 
                              (fft_freqs, fft_magnitude, fft_freq), autocorr, fft_true, fft_spacing)
            else:
               self.root.after(0, self.update_display, note, hz, cents, 
                                yin_freq, frame, yin_cmnd, 
                                (fft_freqs, fft_magnitude, fft_freq),
                                autocorr, fft_true, fft_spacing)
            
    
    def process_file_audio(self):
        """Process audio from loaded file."""
        global file_position, is_running
        last_update = time.time()
        
        while is_running and file_position < len(file_audio_data) - FRAME_SIZE:
            now = time.time()
            if now - last_update < 0.05:
                time.sleep(0.01)
                continue
            
            last_update = now
            
            # Get frame from file
            frame = file_audio_data[file_position:file_position + FRAME_SIZE]
            file_position += HOP_SIZE
            
            # Update progress
            progress = (file_position / len(file_audio_data)) * 100
            
            if np.max(np.abs(frame)) < 0.001:
                self.root.after(0, self.update_display, None, None, None, None, frame, None, None, None)
                self.root.after(0, lambda p=progress: self.status_label.config(
                    text=f"Processing: {p:.1f}%", fg="#00ff00"))
                continue
            
            # Detect pitch using all methods
            yin_freq, yin_cmnd = yin_pitch(frame, self.sample_rate)
            fft_freq, fft_freqs, fft_magnitude = fft_pitch(frame, self.sample_rate)
            fft_true = self.fft_true_pitch(frame, self.sample_rate)
            fft_spacing = fft_peak_spacing_pitch(frame, self.sample_rate)

            if yin_freq and fft_freq:
                freq_diff = abs(yin_freq - fft_freq)
                if freq_diff > 20:
                    ratio = fft_freq / yin_freq
                    if 1.9 < ratio < 2.1 or 2.9 < ratio < 3.1:
                        print(f"⚠️ FFT picked harmonic ({fft_freq:.1f} Hz, {ratio:.1f}x)")
                        print(f"✅ YIN found fundamental ({yin_freq:.1f} Hz)")
            
            # Compute autocorrelation
            autocorr = np.correlate(frame, frame, mode='full')
            autocorr = autocorr[len(autocorr)//2:]
            autocorr = autocorr / autocorr[0] if autocorr[0] != 0 else autocorr
            
            # Hybrid truth logic (same as live path)
            candidates = []
            if yin_freq:
                candidates.append(yin_freq)
            if fft_true:
                candidates.append(fft_true)
            if fft_spacing:
                candidates.append(fft_spacing)

            if len(candidates) >= 2:
                final_freq = np.median(candidates)
            elif len(candidates) == 1:
                final_freq = candidates[0]
            else:
                final_freq = None

            freq_filtered = median_filter_pitch(final_freq)
            
            if freq_filtered is not None:
                note, hz, cents = hz_to_note(freq_filtered)
                self.root.after(0, self.update_display, note, hz, cents, 
                              yin_freq, frame, yin_cmnd, 
                              (fft_freqs, fft_magnitude, fft_freq), autocorr, fft_true, fft_spacing)
            else:
                self.root.after(0, self.update_display, None, None, None,
                              yin_freq, frame, yin_cmnd,
                              (fft_freqs, fft_magnitude, fft_freq), autocorr, fft_true, fft_spacing)
            
            self.root.after(0, lambda p=progress: self.status_label.config(
                text=f"Processing: {p:.1f}%", fg="#00ff00"))
        
        # File finished
        if is_running:
            self.root.after(0, lambda: self.status_label.config(
                text="File processing complete", fg="#00ff00"))
            time.sleep(1)
            # Auto-stop
            is_running = False
            self.root.after(0, self.auto_stop)
    
    def auto_stop(self):
        """Auto-stop after file processing."""
        self.start_button.config(text="START DETECTOR", bg="#00aa00", activebackground="#00ff00")
        self.load_file_btn.config(state="normal")
        self.live_mode_btn.config(state="normal")
        self.file_mode_btn.config(state="normal")

    def update_display(self, note, freq, cents, yin_freq,
                   time_data, yin_data, fft_data,
                   autocorr, fft_true=None, fft_spacing=None):

        if note:
            self.note_label.config(text=note, fg="#00ffff")
            self.cents_label.config(text=f"{cents:+.0f} cents")
        else:
            self.note_label.config(text="--", fg="#666666")
            self.cents_label.config(text="0 cents")
        
        # Update frequency labels
        if yin_freq:
            self.yin_freq_label.config(text=f"{yin_freq:.2f} Hz")
        else:
            self.yin_freq_label.config(text="--- Hz")
            
        if fft_spacing:
            self.fft_freq_label.config(text=f"{fft_spacing:.2f} Hz (Spacing)")
        elif fft_true:
            self.fft_freq_label.config(text=f"{fft_true:.2f} Hz (HPS)")
        elif fft_data and fft_data[2]:
            self.fft_freq_label.config(text=f"{fft_data[2]:.2f} Hz")
        else:
            self.fft_freq_label.config(text="--- Hz")

        
        # Update graphs
        self.update_graphs(time_data, yin_data, fft_data, autocorr)
    
    def update_graphs(self, time_data, yin_data, fft_data, autocorr):
        # Clear all plots
        self.ax_time.clear()
        self.ax_fft.clear()
        self.ax_yin.clear()
        self.ax_autocorr.clear()
        
        # Time domain
        if time_data is not None:
            self.ax_time.plot(time_data, color='#00ff00', linewidth=0.5)
            self.ax_time.set_title('Time Domain', color='white', fontsize=10)
            self.ax_time.set_ylabel('Amplitude', color='white', fontsize=8)
            self.ax_time.grid(True, alpha=0.2)
        
        # FFT Magnitude
        if fft_data is not None:
            freqs, magnitude, peak_freq = fft_data
            self.ax_fft.plot(freqs[:len(freqs)//4], magnitude[:len(magnitude)//4], 
                           color='#00aaff', linewidth=0.8)
            if peak_freq:
                self.ax_fft.axvline(peak_freq, color='#ff0000', linestyle='--', 
                                  linewidth=1, label=f'Peak: {peak_freq:.1f} Hz')
                self.ax_fft.legend(fontsize=7, facecolor='#2a2a2a', 
                                 edgecolor='white', labelcolor='white')
            self.ax_fft.set_title('FFT Magnitude Spectrum', color='white', fontsize=10)
            self.ax_fft.set_ylabel('Magnitude', color='white', fontsize=8)
            self.ax_fft.set_xlabel('Frequency (Hz)', color='white', fontsize=8)
            self.ax_fft.grid(True, alpha=0.2)
        
        # YIN CMND
        if yin_data is not None:
            self.ax_yin.plot(yin_data, color='#ffaa00', linewidth=0.8)
            self.ax_yin.axhline(0.15, color='#ff0000', linestyle='--', 
                              linewidth=1, alpha=0.5, label='Threshold')
            self.ax_yin.set_title('YIN Cumulative Mean Normalized Difference', 
                                color='white', fontsize=10)
            self.ax_yin.set_ylabel('CMND', color='white', fontsize=8)
            self.ax_yin.grid(True, alpha=0.2)
            self.ax_yin.legend(fontsize=7, facecolor='#2a2a2a', 
                             edgecolor='white', labelcolor='white')
        
        # Autocorrelation
        if autocorr is not None:
            self.ax_autocorr.plot(autocorr[:len(autocorr)//4], 
                                color='#ff00ff', linewidth=0.8)
            self.ax_autocorr.set_title('Autocorrelation', color='white', fontsize=10)
            self.ax_autocorr.set_ylabel('Correlation', color='white', fontsize=8)
            self.ax_autocorr.set_xlabel('Lag (samples)', color='white', fontsize=8)
            self.ax_autocorr.grid(True, alpha=0.2)
        
        # Style all axes
        for ax in [self.ax_time, self.ax_fft, self.ax_yin, self.ax_autocorr]:
            ax.set_facecolor('#1e1e1e')
            ax.tick_params(colors='white', labelsize=7)
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.spines['right'].set_color('white')
        
        self.canvas.draw()
    
    def reset_display(self):
        self.note_label.config(text="--", fg="#666666")
        self.yin_freq_label.config(text="--- Hz")
        self.fft_freq_label.config(text="--- Hz")
        self.cents_label.config(text="0 cents")
        
        for ax in [self.ax_time, self.ax_fft, self.ax_yin, self.ax_autocorr]:
            ax.clear()
        self.canvas.draw()

# ----------------- Main -----------------
if __name__ == "__main__":
    root = tk.Tk()
    app = GuitarTunerGUI(root)
    root.mainloop()