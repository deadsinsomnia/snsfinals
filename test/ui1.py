import numpy as np
import sounddevice as sd
import sys
from collections import deque
import time
import tkinter as tk
from tkinter import ttk
import threading
import math

# ----------------- Configuration -----------------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FRAME_SIZE = 16384
HOP_SIZE = 2048
PITCH_MIN = 60
PITCH_MAX = 1000

# Circular buffer for audio
audio_buffer = None
is_running = False

# Pitch history for median filtering
pitch_history = deque(maxlen=5)

# ----------------- Frequency to Note -----------------
def hz_to_note(freq):
    """Convert frequency in Hz to musical note name."""
    if freq is None or freq <= 0:
        return None, None, None
    n = int(round(12 * np.log2(freq / 440.0) + 69))
    note = NOTE_NAMES[n % 12]
    octave = n // 12 - 1
    cents = 1200 * np.log2(freq / (440 * 2**((n-69)/12)))
    return f"{note}{octave}", freq, cents, n % 12

# ----------------- YIN Algorithm -----------------
def yin_pitch(frame, sample_rate, threshold=0.15):
    """YIN algorithm for fundamental frequency detection - optimized for guitar and piano."""
    window = np.hanning(len(frame))
    frame = frame * window
    
    tau_max = len(frame) // 2
    diff = np.zeros(tau_max)
    
    for tau in range(1, tau_max):
        diff[tau] = np.sum((frame[:-tau] - frame[tau:]) ** 2)
    
    cmnd = np.ones(tau_max)
    cmnd[0] = 1
    
    for tau in range(1, tau_max):
        if diff[:tau].sum() != 0:
            cmnd[tau] = diff[tau] / (diff[:tau].sum() / tau)
        else:
            cmnd[tau] = 1
    
    tau_min = int(sample_rate / PITCH_MAX)
    tau_max_limit = int(sample_rate / PITCH_MIN)
    
    if tau_max_limit >= len(cmnd):
        tau_max_limit = len(cmnd) - 1
    
    tau = tau_min
    candidates = []
    
    while tau < tau_max_limit:
        if cmnd[tau] < threshold:
            start_tau = tau
            while tau + 1 < tau_max_limit and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
            candidates.append((tau, cmnd[tau]))
            tau += 1
        tau += 1
    
    if not candidates and threshold < 0.5:
        return yin_pitch(frame, sample_rate, threshold=threshold + 0.1)
    
    if not candidates:
        return None
    
    best_candidate = None
    best_score = float('inf')
    
    for tau, cmnd_val in candidates:
        freq = sample_rate / tau
        
        is_likely_harmonic = False
        for other_tau, _ in candidates:
            other_freq = sample_rate / other_tau
            for harmonic in [2, 3, 4]:
                if abs(freq - other_freq * harmonic) < 10:
                    is_likely_harmonic = True
                    break
        
        score = cmnd_val * (2.0 if is_likely_harmonic else 1.0)
        
        if score < best_score:
            best_score = score
            best_candidate = tau
    
    tau = best_candidate
    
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
        return freq
    
    return None

def median_filter_pitch(freq):
    """Apply median filtering to stabilize pitch detection."""
    if freq is None:
        return None
    
    pitch_history.append(freq)
    
    if len(pitch_history) < 3:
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
        self.root.title("Pitch Detector")
        self.root.geometry("700x700")
        self.root.configure(bg="#1a1a2e")
        
        self.sample_rate = 44100
        self.stream = None
        self.current_note_index = None
        self.current_cents = 0
        
        # Create GUI elements
        self.create_widgets()
        
        # Start with device selection
        self.populate_devices()
        
        # Auto-start
        self.root.after(100, self.auto_start)
        
    def create_widgets(self):
        # Title
        title = tk.Label(self.root, text="PITCH DETECTOR", 
                        font=("Arial", 28, "bold"), 
                        bg="#1a1a2e", fg="#00d4ff")
        title.pack(pady=20)
        
        # Device selection (compact)
        device_frame = tk.Frame(self.root, bg="#1a1a2e")
        device_frame.pack(pady=5)
        
        tk.Label(device_frame, text="Input:", 
                font=("Arial", 10), bg="#1a1a2e", fg="#aaaaaa").pack(side=tk.LEFT, padx=5)
        
        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(device_frame, textvariable=self.device_var, 
                                        width=35, state="readonly", font=("Arial", 9))
        self.device_combo.pack(side=tk.LEFT, padx=5)
        self.device_combo.bind("<<ComboboxSelected>>", self.on_device_change)
        
        # Main circular display
        self.canvas = tk.Canvas(self.root, width=500, height=500, 
                               bg="#1a1a2e", highlightthickness=0)
        self.canvas.pack(pady=20)
        
        # Draw the circular note wheel
        self.draw_note_wheel()
        
        # Center displays
        self.center_note = self.canvas.create_text(250, 200, text="--", 
                                                   font=("Arial", 72, "bold"), 
                                                   fill="#00d4ff")
        
        self.center_freq = self.canvas.create_text(250, 270, text="--- Hz", 
                                                   font=("Arial", 18), 
                                                   fill="#ffffff")
        
        self.center_cents = self.canvas.create_text(250, 300, text="0 cents", 
                                                    font=("Arial", 14), 
                                                    fill="#aaaaaa")
        
        # Tuning indicator arc (will be drawn dynamically)
        self.indicator_arc = None
        
        # Status at bottom
        self.status_label = tk.Label(self.root, text="Initializing...", 
                                     font=("Arial", 10),
                                     bg="#1a1a2e", fg="#888888")
        self.status_label.pack(pady=10)
        
    def draw_note_wheel(self):
        """Draw the circular note wheel."""
        center_x, center_y = 250, 250
        radius = 200
        
        # Draw outer circle
        self.canvas.create_oval(center_x - radius, center_y - radius,
                               center_x + radius, center_y + radius,
                               outline="#333344", width=3)
        
        # Draw inner circle
        inner_radius = 150
        self.canvas.create_oval(center_x - inner_radius, center_y - inner_radius,
                               center_x + inner_radius, center_y + inner_radius,
                               outline="#333344", width=2)
        
        # Draw note markers
        for i, note in enumerate(NOTE_NAMES):
            angle = (i * 30 - 90) * math.pi / 180  # Start from top, go clockwise
            
            # Outer position for note name
            x = center_x + radius * 0.85 * math.cos(angle)
            y = center_y + radius * 0.85 * math.sin(angle)
            
            # Note name
            self.canvas.create_text(x, y, text=note, 
                                   font=("Arial", 16, "bold"), 
                                   fill="#666677", tags=f"note_{i}")
            
            # Tick mark
            x1 = center_x + (radius - 20) * math.cos(angle)
            y1 = center_y + (radius - 20) * math.sin(angle)
            x2 = center_x + radius * math.cos(angle)
            y2 = center_y + radius * math.sin(angle)
            self.canvas.create_line(x1, y1, x2, y2, fill="#444455", width=2)
        
    def highlight_note(self, note_index, cents):
        """Highlight the detected note on the wheel."""
        # Reset all notes to default color
        for i in range(12):
            self.canvas.itemconfig(f"note_{i}", fill="#666677")
        
        # Highlight current note
        if note_index is not None:
            self.canvas.itemconfig(f"note_{note_index}", fill="#00d4ff")
            
            # Draw tuning indicator arc
            center_x, center_y = 250, 250
            radius = 175
            
            # Calculate angle for the note
            base_angle = note_index * 30 - 90
            
            # Offset based on cents (-50 to +50 cents)
            cents_clamped = max(-50, min(50, cents))
            angle_offset = (cents_clamped / 50) * 15  # ±15 degrees max
            
            start_angle = base_angle - angle_offset
            
            # Color based on tuning
            if abs(cents) <= 5:
                color = "#00ff00"
            elif abs(cents) <= 10:
                color = "#ffff00"
            else:
                color = "#ff4444"
            
            # Delete old indicator
            if self.indicator_arc:
                self.canvas.delete(self.indicator_arc)
            
            # Draw new indicator (small arc)
            self.indicator_arc = self.canvas.create_arc(
                center_x - radius, center_y - radius,
                center_x + radius, center_y + radius,
                start=start_angle - 5, extent=10,
                fill=color, outline=color, width=8,
                style=tk.ARC
            )
            
            # Draw pointer
            angle_rad = start_angle * math.pi / 180
            x1 = center_x + 140 * math.cos(angle_rad)
            y1 = center_y + 140 * math.sin(angle_rad)
            x2 = center_x + 190 * math.cos(angle_rad)
            y2 = center_y + 190 * math.sin(angle_rad)
            
            self.canvas.create_line(x1, y1, x2, y2, fill=color, width=6, 
                                   tags="pointer", arrow=tk.LAST, arrowshape=(10, 12, 5))
        else:
            # Clear indicator
            if self.indicator_arc:
                self.canvas.delete(self.indicator_arc)
            self.canvas.delete("pointer")
    
    def populate_devices(self):
        devices = sd.query_devices()
        self.input_devices = []
        
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                self.input_devices.append((i, dev))
        
        device_names = [f"{dev['name']}" for i, dev in self.input_devices]
        self.device_combo['values'] = device_names
        
        if self.input_devices:
            self.device_combo.current(0)
    
    def on_device_change(self, event=None):
        """Handle device change."""
        if is_running:
            self.stop_tuner()
            self.root.after(100, self.start_tuner)
    
    def auto_start(self):
        """Auto-start the tuner."""
        self.start_tuner()
    
    def start_tuner(self):
        global is_running, audio_buffer, pitch_history
        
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
            
            self.status_label.config(text="Listening...", fg="#00ff00")
            
            # Start processing thread
            self.processing_thread = threading.Thread(target=self.process_audio, daemon=True)
            self.processing_thread.start()
            
        except Exception as e:
            is_running = False
            self.status_label.config(text=f"Error: {e}", fg="#ff0000")
    
    def stop_tuner(self):
        global is_running
        is_running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
    
    def process_audio(self):
        last_update = time.time()
        
        while is_running:
            if len(audio_buffer) < FRAME_SIZE:
                time.sleep(0.01)
                continue
            
            now = time.time()
            if now - last_update < 0.08:
                time.sleep(0.01)
                continue
            
            last_update = now
            
            frame = np.array(list(audio_buffer))
            
            if np.max(np.abs(frame)) < 0.01:
                pitch_history.clear()
                self.root.after(0, self.update_display, None, None, None, None)
                continue
            
            freq = yin_pitch(frame, self.sample_rate)
            freq_filtered = median_filter_pitch(freq)
            
            if freq_filtered is not None:
                result = hz_to_note(freq_filtered)
                if result and len(result) == 4:
                    note, hz, cents, note_index = result
                    self.root.after(0, self.update_display, note, hz, cents, note_index)
            else:
                self.root.after(0, self.update_display, None, None, None, None)
    
    def update_display(self, note, freq, cents, note_index):
        if note:
            self.canvas.itemconfig(self.center_note, text=note, fill="#00d4ff")
            self.canvas.itemconfig(self.center_freq, text=f"{freq:.1f} Hz")
            self.canvas.itemconfig(self.center_cents, text=f"{cents:+.0f} cents")
            self.highlight_note(note_index, cents)
            
            if abs(cents) <= 5:
                status_text = "IN TUNE ✓"
                status_color = "#00ff00"
            elif abs(cents) <= 10:
                status_text = "Close..."
                status_color = "#ffff00"
            else:
                direction = "sharp" if cents > 0 else "flat"
                status_text = f"Too {direction}"
                status_color = "#ff4444"
            
            self.status_label.config(text=status_text, fg=status_color)
        else:
            self.canvas.itemconfig(self.center_note, text="--", fill="#666666")
            self.canvas.itemconfig(self.center_freq, text="--- Hz")
            self.canvas.itemconfig(self.center_cents, text="0 cents")
            self.highlight_note(None, 0)
            self.canvas.delete("pointer")
            self.status_label.config(text="Waiting for sound...", fg="#888888")

# ----------------- Main -----------------
if __name__ == "__main__":
    root = tk.Tk()
    app = GuitarTunerGUI(root)
    root.mainloop()