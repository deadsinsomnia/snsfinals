# modern_pitch_detector.py
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.signal import find_peaks
from pydub import AudioSegment
import sounddevice as sd
import simpleaudio as sa
import threading
import time
from collections import deque

# -----------------------
# Configuration / UX
# -----------------------
FRAME_SIZE = 4096           # window length for FFT (power-of-two recommended)
HOP_SIZE = 2048             # hop size for overlap processing
SAMPLE_RATE = 44100
THROTTLE_S = 0.12           # minimum seconds between UI updates
PITCH_MIN = 40
PITCH_MAX = 2000
MAX_HISTORY = 800           # max number of pitch points to keep for plotting

NOTE_NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]

def hz_to_note(freq):
    if freq is None or freq <= 0:
        return "—"
    n = int(round(12 * np.log2(freq / 440.0) + 69))
    note = NOTE_NAMES[n % 12]
    octave = n // 12 - 1
    return f"{note}{octave}"

# -----------------------
# Signal processing
# -----------------------
hann_window = np.hanning(FRAME_SIZE)

def find_dominant_freq(frame, sr):
    """Window -> FFT -> peak detection. Returns dominant freq in Hz or None."""
    if len(frame) < FRAME_SIZE:
        # zero-pad
        frame = np.pad(frame, (0, FRAME_SIZE - len(frame)), mode='constant')

    windowed = frame * hann_window
    spectrum = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(len(windowed), 1.0 / sr)

    # ignore DC bin
    spectrum[0] = 0.0

    # dynamic threshold to avoid spurious tiny peaks
    peak_thresh = np.max(spectrum) * 0.15
    peaks, props = find_peaks(spectrum, height=peak_thresh, distance=3)

    if peaks.size == 0:
        return None, freqs, spectrum

    # pick the peak with max magnitude among the found peaks
    idx = peaks[np.argmax(spectrum[peaks])]
    f0 = freqs[idx]
    return float(f0), freqs, spectrum

# -----------------------
# GUI App
# -----------------------
class ModernPitchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎤 Modern Pitch Detector — Signal & Systems")
        self.root.geometry("880x700")
        self.root.configure(bg="#f8fafc")  # subtle light background

        # state
        self.audio_data = None
        self.sample_rate = SAMPLE_RATE
        self.playing = False
        self.mic_running = False
        self.play_obj = None

        # circular buffer for microphone streaming (keeps overlap)
        self._mic_buffer = deque(maxlen=FRAME_SIZE*4)

        # pitch history (deque for fast appends/pops)
        self.pitch_history = deque(maxlen=MAX_HISTORY)
        self.time_history = deque(maxlen=MAX_HISTORY)

        # last update time to throttle GUI
        self.last_update = 0.0

        # build UI
        self._build_ui()
        # build matplotlib figures
        self._build_plots()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#eef2ff", pady=10, padx=10)
        header.pack(fill="x", padx=12, pady=(12,6))

        self.live_label = tk.Label(header, text="Live Pitch: — Hz → —", font=("Helvetica", 18, "bold"), bg="#eef2ff", fg="#1f2937")
        self.live_label.pack(anchor="w")

        self.final_label = tk.Label(header, text="Final Dominant Pitch: — Hz → —", font=("Helvetica", 12), bg="#eef2ff", fg="#374151")
        self.final_label.pack(anchor="w", pady=(6,0))

        # main frame for graphs + controls
        main = tk.Frame(self.root, bg="#f8fafc")
        main.pack(fill="both", expand=True, padx=12, pady=8)

        # left: plots
        plot_frame = tk.Frame(main, bg="#f8fafc")
        plot_frame.pack(side="left", fill="both", expand=True)

        # right: controls
        control_frame = tk.Frame(main, width=260, bg="#f8fafc", padx=10)
        control_frame.pack(side="right", fill="y")

        # Buttons and controls
        btn_load = tk.Button(control_frame, text="Load Audio File", command=self.load_file, width=22)
        btn_load.pack(pady=(20,8))

        self.play_btn = tk.Button(control_frame, text="Play & Analyze File", command=self.play_file, width=22, state="normal")
        self.play_btn.pack(pady=8)

        self.mic_btn = tk.Button(control_frame, text="Start Microphone", command=self.toggle_microphone, width=22)
        self.mic_btn.pack(pady=8)

        # options
        opt_label = tk.Label(control_frame, text="Options", bg="#f8fafc", font=("Helvetica", 10, "bold"))
        opt_label.pack(pady=(24,6))

        self.smooth_var = tk.BooleanVar(value=True)
        tk.Checkbutton(control_frame, text="Smooth pitch (moving average)", variable=self.smooth_var, bg="#f8fafc").pack(anchor="w", pady=4)

        tk.Label(control_frame, text="Display Range (Hz)", bg="#f8fafc").pack(pady=(12,4))
        self.range_scale = tk.Scale(control_frame, from_=500, to=4000, orient="horizontal", length=200)
        self.range_scale.set(2000)
        self.range_scale.pack()

        tk.Label(control_frame, text=" ", bg="#f8fafc").pack(expand=True)

        # store plot_frame for later
        self.plot_frame = plot_frame

    def _build_plots(self):
        # create matplotlib figure with two subplots: top = pitch history, bottom = FFT magnitude
        self.fig, (self.ax_pitch, self.ax_spec) = plt.subplots(2, 1, figsize=(7.5,7), dpi=100)
        plt.subplots_adjust(hspace=0.5)

        # nice styling
        self.ax_pitch.set_title("Pitch Over Time (Detected f₀)")
        self.ax_pitch.set_xlabel("Frames")
        self.ax_pitch.set_ylabel("Frequency (Hz)")

        self.ax_spec.set_title("Current Frame — Frequency Domain (Magnitude)")
        self.ax_spec.set_xlabel("Frequency (Hz)")
        self.ax_spec.set_ylabel("Magnitude")

        # embed in Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # -----------------------
    # File loading & playback
    # -----------------------
    def load_file(self):
        path = filedialog.askopenfilename(filetypes=[("Audio", "*.wav *.mp3 *.flac *.m4a")])
        if not path:
            return
        audio = AudioSegment.from_file(path).set_channels(1).set_frame_rate(SAMPLE_RATE)
        arr = np.array(audio.get_array_of_samples(), dtype=np.float32)
        # normalize to -1..1
        if arr.size == 0:
            messagebox.showerror("Load Error", "Could not read audio samples.")
            return
        arr /= np.max(np.abs(arr))
        self.audio_data = arr
        self.sample_rate = audio.frame_rate
        self.final_label.config(text="Final Dominant Pitch: — Hz → —")
        messagebox.showinfo("Loaded", "Audio file loaded successfully.")

    def play_file(self):
        if self.audio_data is None:
            messagebox.showwarning("No file", "Load an audio file first.")
            return
        if self.playing:
            return
        self.playing = True
        self.play_btn.config(state="disabled")
        self.final_label.config(text="Final Dominant Pitch: — Hz → —")
        threading.Thread(target=self._playback_and_analyze, daemon=True).start()

    def _playback_and_analyze(self):
        # play using simpleaudio (int16)
        audio_int16 = (self.audio_data * 32767).astype(np.int16)
        self.play_obj = sa.play_buffer(audio_int16, 1, 2, self.sample_rate)

        self.pitch_history.clear()
        self.time_history.clear()
        start_time = time.time()

        # analyze frames while playback alive
        for start in range(0, len(self.audio_data) - FRAME_SIZE, HOP_SIZE):
            if not self.playing:
                break
            if not self.play_obj.is_playing():
                break

            frame = self.audio_data[start:start + FRAME_SIZE]
            f0, freqs, spectrum = find_dominant_freq(frame, self.sample_rate)
            if f0 is not None and PITCH_MIN < f0 < PITCH_MAX:
                self.pitch_history.append(f0)
                self.time_history.append(time.time() - start_time)
            # schedule GUI update (throttled inside)
            self.root.after(0, self._gui_update, f0, freqs, spectrum)

            # small sleep to yield CPU (not for timing accuracy)
            time.sleep(HOP_SIZE / self.sample_rate * 0.3)

        # wait for playback to finish
        if self.play_obj is not None:
            self.play_obj.wait_done()

        # compute final pitch (mean of pitch_history)
        if len(self.pitch_history) > 0:
            avg = float(np.mean(self.pitch_history))
            self.root.after(0, lambda: self.final_label.config(
                text=f"Final Dominant Pitch: {avg:.1f} Hz → {hz_to_note(avg)}"
            ))
        self.playing = False
        self.root.after(0, lambda: self.play_btn.config(state="normal"))

    # -----------------------
    # Microphone streaming
    # -----------------------
    def toggle_microphone(self):
        if self.mic_running:
            # stop
            self.mic_running = False
            self.mic_btn.config(text="Start Microphone")
        else:
            # start
            self.mic_running = True
            self.mic_btn.config(text="Stop Microphone")
            self.pitch_history.clear()
            self.time_history.clear()
            self._mic_buffer.clear()
            threading.Thread(target=self._start_mic_stream, daemon=True).start()

    def _start_mic_stream(self):
        try:
            with sd.InputStream(channels=1, samplerate=SAMPLE_RATE, blocksize=HOP_SIZE, callback=self._mic_callback):
                while self.mic_running:
                    sd.sleep(100)
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Microphone Error", str(e)))
            self.mic_running = False
            self.mic_btn.config(text="Start Microphone")

        # on stop, compute final pitch if any
        if len(self.pitch_history) > 0:
            avg = float(np.mean(self.pitch_history))
            self.root.after(0, lambda: self.final_label.config(
                text=f"Final Dominant Pitch: {avg:.1f} Hz → {hz_to_note(avg)}"
            ))

    def _mic_callback(self, indata, frames, timeinfo, status):
        if status:
            # ignore or handle
            pass
        mono = indata[:, 0].astype(np.float32)
        # normalize block if needed (avoid clipping)
        if np.max(np.abs(mono)) > 0:
            mono = mono / np.max(np.abs(mono))

        # append to mic buffer
        self._mic_buffer.extend(mono.tolist())

        # when enough samples accumulated, process frames with overlap
        buf = np.array(self._mic_buffer, dtype=np.float32)
        if len(buf) >= FRAME_SIZE:
            # take frames with hop size increments (but only process one per callback for efficiency)
            frame = buf[-FRAME_SIZE:]  # use the most recent FRAME_SIZE samples
            f0, freqs, spectrum = find_dominant_freq(frame, SAMPLE_RATE)
            if f0 is not None and PITCH_MIN < f0 < PITCH_MAX:
                self.pitch_history.append(f0)
                self.time_history.append(time.time())
            # schedule GUI update (throttle applied inside)
            self.root.after(0, self._gui_update, f0, freqs, spectrum)

    # -----------------------
    # GUI update (throttled)
    # -----------------------
    def _gui_update(self, f0, freqs, spectrum):
        # throttle UI updates
        now = time.time()
        if now - self.last_update < THROTTLE_S:
            return
        self.last_update = now

        # update live label
        if f0 is None:
            self.live_label.config(text="Live Pitch: — Hz → —")
        else:
            self.live_label.config(text=f"Live Pitch: {f0:.1f} Hz → {hz_to_note(f0)}")

        # Draw pitch history (smoothed if requested)
        self.ax_pitch.clear()
        self.ax_pitch.set_title("Pitch Over Time (Detected f₀)")
        self.ax_pitch.set_xlabel("Frames")
        self.ax_pitch.set_ylabel("Frequency (Hz)")
        disp_max = max(2000, self.range_scale.get())
        self.ax_pitch.set_ylim(PITCH_MIN - 20, disp_max)

        if len(self.pitch_history) > 0:
            data = np.array(self.pitch_history)
            if self.smooth_var.get() and len(data) >= 5:
                # simple moving average smoothing
                window = 5
                smooth = np.convolve(data, np.ones(window)/window, mode="valid")
                x = np.arange(len(smooth))
                self.ax_pitch.plot(x, smooth, linewidth=2, color="#4F46E5")
            else:
                x = np.arange(len(data))
                self.ax_pitch.plot(x, data, linewidth=1.5, color="#4F46E5")

        # Draw current spectrum if available
        self.ax_spec.clear()
        self.ax_spec.set_title("Current Frame — Frequency Domain (Magnitude)")
        self.ax_spec.set_xlabel("Frequency (Hz)")
        self.ax_spec.set_ylabel("Magnitude")
        self.ax_spec.set_xlim(0, disp_max)
        if spectrum is not None and freqs is not None:
            self.ax_spec.plot(freqs, spectrum, color="#ef4444")
            # mark dominant frequency
            if f0 is not None:
                self.ax_spec.axvline(f0, color="orange", linestyle="--", linewidth=1.5)
                self.ax_spec.text(f0, np.max(spectrum)*0.6, f"{f0:.0f} Hz", color="orange", ha="center")

        # redraw canvas
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw()

    # -----------------------
    # cleanup
    # -----------------------
    def _on_close(self):
        # stop microphone and playback
        self.mic_running = False
        self.playing = False
        try:
            if self.play_obj is not None:
                self.play_obj.stop()
        except Exception:
            pass
        self.root.destroy()

# -----------------------
# Run
# -----------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = ModernPitchApp(root)
    root.mainloop()
