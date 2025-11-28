import tkinter as tk
from tkinter import filedialog
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.fft import fft
from pydub import AudioSegment
import simpleaudio as sa
import sounddevice as sd
import threading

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

class PitchDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎤 Pitch Detector (File + Microphone)")
        self.pitch_history = []
        self.audio_data = None
        self.sample_rate = None
        self.running = False

        # Labels
        self.live_label = tk.Label(root, text="Live Pitch: — Hz → —", font=("Arial", 14))
        self.live_label.pack(pady=5)
        self.final_label = tk.Label(root, text="Final Dominant Pitch: — Hz → —", font=("Arial", 14))
        self.final_label.pack(pady=5)

        # Pitch chart
        self.fig, self.ax = plt.subplots(figsize=(6,2))
        self.ax.set_ylim(40, 2000)
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(pady=10)

        # Spectrogram
        self.fig_spec, self.ax_spec = plt.subplots(figsize=(6,3))
        self.canvas_spec = FigureCanvasTkAgg(self.fig_spec, master=root)
        self.canvas_spec.get_tk_widget().pack(pady=10)

        # Buttons
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=5)
        tk.Button(btn_frame, text="Load Audio File", command=self.load_file).grid(row=0, column=0, padx=5)
        tk.Button(btn_frame, text="Play & Analyze File", command=self.play_file).grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text="Start Microphone", command=self.toggle_microphone).grid(row=0, column=2, padx=5)

    # ---------------- File Playback ----------------
    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.flac")])
        if not file_path:
            return
        audio = AudioSegment.from_file(file_path)
        audio = audio.set_channels(1).set_frame_rate(44100)  # mono, 44.1kHz
        self.sample_rate = audio.frame_rate
        self.audio_data = np.array(audio.get_array_of_samples()).astype(np.float32)
        tk.messagebox.showinfo("File Loaded", "Audio file loaded successfully!")

    def play_file(self):
        if self.audio_data is None:
            tk.messagebox.showwarning("No File", "Please load an audio file first.")
            return

        threading.Thread(target=self._play_file_thread).start()

    def _play_file_thread(self):
        frame_size = 2048
        hop_size = 1024
        self.pitch_history.clear()
        self.ax.clear()
        self.ax.set_ylim(40, 2000)

        # Play audio
        play_obj = sa.play_buffer(self.audio_data.astype(np.int16), 1, 2, self.sample_rate)

        for start in range(0, len(self.audio_data)-frame_size, hop_size):
            frame = self.audio_data[start:start+frame_size]
            dom_freq = get_dominant_freq(frame, self.sample_rate)
            if 40 < dom_freq < 2000:
                self.pitch_history.append(dom_freq)
                self.live_label.config(text=f"Live Pitch: {dom_freq:.1f} Hz → {to_note_name(dom_freq)}")
                # Update chart
                self.ax.clear()
                self.ax.plot(self.pitch_history, color="#4F46E5")
                self.ax.set_ylim(40, 2000)
                self.canvas.draw()
                # Update spectrogram
                self.ax_spec.clear()
                self.ax_spec.specgram(frame, NFFT=1024, Fs=self.sample_rate, noverlap=512, cmap="inferno")
                self.canvas_spec.draw()
                self.root.update()

        avg_freq = np.mean(self.pitch_history)
        self.final_label.config(text=f"Final Dominant Pitch: {avg_freq:.1f} Hz → {to_note_name(avg_freq)}")
        play_obj.wait_done()

    # ---------------- Microphone ----------------
    def toggle_microphone(self):
        if self.running:
            self.running = False
        else:
            self.running = True
            threading.Thread(target=self.microphone_stream).start()

    def microphone_stream(self):
        frame_size = 2048
        hop_size = 512
        self.pitch_history.clear()
        self.ax.clear()
        self.ax.set_ylim(40, 2000)
        sample_rate = 44100

        def callback(indata, frames, time, status):
            if not self.running:
                raise sd.CallbackStop()
            mono = indata[:,0]
            for start in range(0, len(mono)-frame_size, hop_size):
                frame = mono[start:start+frame_size]
                dom_freq = get_dominant_freq(frame, sample_rate)
                if 40 < dom_freq < 2000:
                    self.pitch_history.append(dom_freq)
                    self.live_label.config(text=f"Live Pitch: {dom_freq:.1f} Hz → {to_note_name(dom_freq)}")
                    # Update chart
                    self.ax.clear()
                    self.ax.plot(self.pitch_history, color="#4F46E5")
                    self.ax.set_ylim(40, 2000)
                    self.canvas.draw()
                    # Update spectrogram
                    self.ax_spec.clear()
                    self.ax_spec.specgram(frame, NFFT=1024, Fs=sample_rate, noverlap=512, cmap="inferno")
                    self.canvas_spec.draw()
                    self.root.update()

        with sd.InputStream(callback=callback, channels=1, samplerate=sample_rate, blocksize=1024):
            while self.running:
                sd.sleep(100)

        if self.pitch_history:
            avg_freq = np.mean(self.pitch_history)
            self.final_label.config(text=f"Final Dominant Pitch: {avg_freq:.1f} Hz → {to_note_name(avg_freq)}")

# ---------------- Run App ----------------
root = tk.Tk()
app = PitchDetectorApp(root)
root.mainloop()
