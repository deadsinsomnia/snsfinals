import numpy as np
import sounddevice as sd
import sys
from collections import deque
import time
import tkinter as tk
from tkinter import ttk
import threading
from scipy import signal

# ----------------- Configuration -----------------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FRAME_SIZE = 4096  # Smaller for faster response
HOP_SIZE = 1024    # Smaller hop for more frequent updates
PITCH_MIN = 80      
PITCH_MAX = 1000

# Circular buffer for audio
audio_buffer = None
is_running = False

# Pitch history for median filtering - reduced size for faster response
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

# ----------------- YIN Algorithm -----------------
def yin_pitch(frame, sample_rate, threshold=0.15):
    """YIN algorithm for fundamental frequency detection - optimized for pitch detection."""
    # Apply window to reduce edge effects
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
    
    # Step 3: Absolute threshold - find FIRST minimum below threshold
    tau_min = int(sample_rate / PITCH_MAX)
    tau_max_limit = int(sample_rate / PITCH_MIN)
    
    # Ensure we have valid range
    if tau_max_limit >= len(cmnd):
        tau_max_limit = len(cmnd) - 1
    
    # Find FIRST local minimum below threshold
    tau = tau_min
    
    while tau < tau_max_limit:
        if cmnd[tau] < threshold:
            # Check if this is a local minimum
            if tau > 0 and tau < len(cmnd) - 1:
                if cmnd[tau] <= cmnd[tau - 1] and cmnd[tau] <= cmnd[tau + 1]:
                    break
        tau += 1
    
    # If no minimum found, take the global minimum
    if tau >= tau_max_limit:
        tau = tau_min + np.argmin(cmnd[tau_min:tau_max_limit])
    
    # Step 4: Parabolic interpolation for better accuracy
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
    
    # Validate frequency is in expected range
    if PITCH_MIN <= freq <= PITCH_MAX:
        return freq
    
    return None

def median_filter_pitch(freq):
    """Apply median filtering to stabilize pitch detection."""
    if freq is None:
        # Don't clear history on None - just skip this frame
        if len(pitch_history) > 0:
            return np.median(list(pitch_history))
        return None
    
    pitch_history.append(freq)
    
    if len(pitch_history) < 2:
        return freq
    
    # Use median of recent detections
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
        self.root.title("Guitar Tuner")
        self.root.geometry("600x450")
        self.root.configure(bg="#1e1e1e")
        
        self.sample_rate = 44100
        self.stream = None
        
        # Create GUI elements
        self.create_widgets()
        
        # Start with device selection
        self.populate_devices()
        
    def create_widgets(self):
        # Title
        title = tk.Label(self.root, text="🎸 GUITAR TUNER 🎸", 
                        font=("Arial", 24, "bold"), 
                        bg="#1e1e1e", fg="#00ff00")
        title.pack(pady=20)
        
        # Device selection
        device_frame = tk.Frame(self.root, bg="#1e1e1e")
        device_frame.pack(pady=10)
        
        tk.Label(device_frame, text="Audio Input:", 
                font=("Arial", 12), bg="#1e1e1e", fg="white").pack(side=tk.LEFT, padx=5)
        
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(device_frame, textvariable=self.device_var, 
                                        width=40, state="readonly")
        self.device_combo.pack(side=tk.LEFT, padx=5)
        
        # Start/Stop button
        self.start_button = tk.Button(self.root, text="START TUNER", 
                                      command=self.toggle_tuner,
                                      font=("Arial", 14, "bold"),
                                      bg="#00aa00", fg="white",
                                      activebackground="#00ff00",
                                      width=20, height=2)
        self.start_button.pack(pady=20)
        
        # Display frame
        display_frame = tk.Frame(self.root, bg="#2a2a2a", relief=tk.RAISED, borderwidth=2)
        display_frame.pack(pady=20, padx=40, fill=tk.BOTH, expand=True)
        
        # Note display
        self.note_label = tk.Label(display_frame, text="--", 
                                   font=("Arial", 48, "bold"),
                                   bg="#2a2a2a", fg="#00ffff")
        self.note_label.pack(pady=10)
        
        # Frequency display
        self.freq_label = tk.Label(display_frame, text="--- Hz", 
                                   font=("Arial", 16),
                                   bg="#2a2a2a", fg="white")
        self.freq_label.pack()
        
        # Cents display
        self.cents_label = tk.Label(display_frame, text="0 cents", 
                                    font=("Arial", 14),
                                    bg="#2a2a2a", fg="white")
        self.cents_label.pack(pady=5)
        
        # Tuning indicator
        self.tuning_canvas = tk.Canvas(display_frame, width=400, height=60, 
                                       bg="#2a2a2a", highlightthickness=0)
        self.tuning_canvas.pack(pady=10)
        
        # Status
        self.status_label = tk.Label(self.root, text="Select device and click START", 
                                     font=("Arial", 10),
                                     bg="#1e1e1e", fg="#888888")
        self.status_label.pack(pady=5)
        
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
    
    def toggle_tuner(self):
        global is_running, audio_buffer, pitch_history
        
        if not is_running:
            # Start tuner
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
                
                self.start_button.config(text="STOP TUNER", bg="#aa0000", activebackground="#ff0000")
                self.device_combo.config(state="disabled")
                self.status_label.config(text="Listening...", fg="#00ff00")
                
                # Start processing thread
                self.processing_thread = threading.Thread(target=self.process_audio, daemon=True)
                self.processing_thread.start()
                
            except Exception as e:
                is_running = False
                self.status_label.config(text=f"Error: {e}", fg="#ff0000")
        else:
            # Stop tuner
            is_running = False
            if self.stream:
                self.stream.stop()
                self.stream.close()
            
            self.start_button.config(text="START TUNER", bg="#00aa00", activebackground="#00ff00")
            self.device_combo.config(state="readonly")
            self.status_label.config(text="Stopped", fg="#888888")
            self.reset_display()
    
    def process_audio(self):
        last_update = time.time()
        
        while is_running:
            if len(audio_buffer) < FRAME_SIZE:
                time.sleep(0.005)
                continue
            
            now = time.time()
            if now - last_update < 0.03:  # Update even more frequently
                time.sleep(0.005)
                continue
            
            last_update = now
            
            frame = np.array(list(audio_buffer))
            
            # Very low threshold - detect even quiet sounds
            if np.max(np.abs(frame)) < 0.001:
                # Keep showing last detection briefly
                if len(pitch_history) > 0:
                    freq_filtered = np.median(list(pitch_history))
                    note, hz, cents = hz_to_note(freq_filtered)
                    self.root.after(0, self.update_display, note, hz, cents, "Low volume")
                else:
                    self.root.after(0, self.update_display, None, None, None, "Waiting for sound...")
                continue
            
            # Detect pitch using YIN
            freq = yin_pitch(frame, self.sample_rate)
            
            # Apply median filtering for stability
            freq_filtered = median_filter_pitch(freq)
            
            if freq_filtered is not None:
                note, hz, cents = hz_to_note(freq_filtered)
                self.root.after(0, self.update_display, note, hz, cents, "Detecting...")
            else:
                # Show "Detecting..." even when no clear pitch
                self.root.after(0, self.update_display, None, None, None, "Detecting...")

    def update_display(self, note, freq, cents, status):
        if note:
            self.note_label.config(text=note, fg="#00ffff")
            self.freq_label.config(text=f"{freq:.2f} Hz")
            self.cents_label.config(text=f"{cents:+.0f} cents")
            self.draw_tuning_indicator(cents)
            self.status_label.config(text=status or "Tuning...", fg="#00ff00")
        else:
            self.note_label.config(text="--", fg="#666666")
            self.freq_label.config(text="--- Hz")
            self.cents_label.config(text="0 cents")
            self.tuning_canvas.delete("all")
            self.status_label.config(text=status, fg="#ffaa00")
    
    def draw_tuning_indicator(self, cents):
        self.tuning_canvas.delete("all")
        
        # Draw center line
        self.tuning_canvas.create_line(200, 10, 200, 50, fill="#666666", width=2)
        
        # Draw scale
        for i in range(-50, 51, 10):
            x = 200 + i * 3
            height = 15 if i % 20 == 0 else 10
            self.tuning_canvas.create_line(x, 30, x, 30 + height, fill="#666666")
        
        # Draw indicator
        cents_clamped = max(-50, min(50, cents))
        indicator_x = 200 + cents_clamped * 3
        
        if abs(cents) <= 5:
            color = "#00ff00"
            text = "IN TUNE"
        elif abs(cents) <= 10:
            color = "#ffff00"
            text = "CLOSE"
        else:
            color = "#ff0000"
            text = "OUT OF TUNE"
        
        self.tuning_canvas.create_oval(indicator_x - 8, 22, indicator_x + 8, 38, 
                                       fill=color, outline="white", width=2)
        
        self.tuning_canvas.create_text(200, 10, text=text, 
                                       font=("Arial", 10, "bold"), fill=color)
    
    def reset_display(self):
        self.note_label.config(text="--", fg="#666666")
        self.freq_label.config(text="--- Hz")
        self.cents_label.config(text="0 cents")
        self.tuning_canvas.delete("all")

# ----------------- Main -----------------
if __name__ == "__main__":
    root = tk.Tk()
    app = GuitarTunerGUI(root)
    root.mainloop()