import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from pydub import AudioSegment
from scipy.fft import fft
import simpleaudio as sa

# ----------------- Utilities -----------------
NOTE_NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]

def to_note_name(freq):
    if freq <= 0:
        return "—"
    n = round(12*np.log2(freq/440)+69)
    return NOTE_NAMES[n%12] + str(n//12-1)

def get_dominant_freq(samples, sample_rate):
    N = len(samples)
    fft_vals = np.abs(fft(samples))[:N//2]
    idx = np.argmax(fft_vals)
    freq = idx * sample_rate / N
    return freq

# ----------------- GUI -----------------
class PitchDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Advanced Pitch Detector")
        self.audio_data = None
        self.sample_rate = None
        self.pitch_history = []

        # File Input & Play Button
        self.file_btn = tk.Button(root, text="Load Audio", command=self.load_file)
        self.file_btn.pack(pady=5)
        self.play_btn = tk.Button(root, text="▶ Play & Analyze", command=self.play_audio, state=tk.DISABLED)
        self.play_btn.pack(pady=5)

        # Labels for live pitch
        self.live_label = tk.Label(root, text="Live Pitch: — Hz → —", font=("Arial", 14))
        self.live_label.pack(pady=5)
        self.final_label = tk.Label(root, text="Final Dominant Pitch: — Hz → —", font=("Arial", 14))
        self.final_label.pack(pady=5)

        # Matplotlib figure for pitch history
        self.fig, self.ax = plt.subplots(figsize=(6,2))
        self.line, = self.ax.plot([], [], color="#4F46E5")
        self.ax.set_ylim(40, 2000)
        self.ax.set_xlabel("Frames")
        self.ax.set_ylabel("Hz")
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(pady=10)

        # Matplotlib figure for spectrogram
        self.fig_spec, self.ax_spec = plt.subplots(figsize=(6,3))
        self.canvas_spec = FigureCanvasTkAgg(self.fig_spec, master=root)
        self.canvas_spec.get_tk_widget().pack(pady=10)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.flac")])
        if not file_path:
            return
        audio = AudioSegment.from_file(file_path)
        audio = audio.set_channels(1).set_frame_rate(44100)  # mono, 44.1 kHz
        self.sample_rate = audio.frame_rate
        self.audio_data = np.array(audio.get_array_of_samples()).astype(np.float32)
        self.play_btn.config(state=tk.NORMAL)

    def play_audio(self):
        if self.audio_data is None:
            return

        # Play audio
        audio_play_obj = sa.play_buffer(
            self.audio_data.astype(np.int16),
            1,
            2,
            self.sample_rate
        )

        frame_size = 2048
        step = 1024
        self.pitch_history.clear()
        self.ax.clear()
        self.ax.set_ylim(40, 2000)
        for start in range(0, len(self.audio_data)-frame_size, step):
            frame = self.audio_data[start:start+frame_size]
            dom_freq = get_dominant_freq(frame, self.sample_rate)
            if 40 < dom_freq < 2000:
                self.pitch_history.append(dom_freq)
                # Update live pitch label
                self.live_label.config(text=f"Live Pitch: {dom_freq:.1f} Hz → {to_note_name(dom_freq)}")
                # Update pitch chart
                self.ax.clear()
                self.ax.plot(self.pitch_history, color="#4F46E5")
                self.ax.set_ylim(40, 2000)
                self.canvas.draw()
                # Update spectrogram
                self.ax_spec.specgram(frame, NFFT=1024, Fs=self.sample_rate, noverlap=512, cmap="inferno")
                self.canvas_spec.draw()
                self.root.update()

        if self.pitch_history:
            avg_freq = np.mean(self.pitch_history)
            self.final_label.config(text=f"Final Dominant Pitch: {avg_freq:.1f} Hz → {to_note_name(avg_freq)}")

        audio_play_obj.wait_done()


# ----------------- Run App -----------------
root = tk.Tk()
app = PitchDetectorApp(root)
root.mainloop()
