import pygame
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import time
from pathlib import Path
from mutagen import File as MutagenFile

class USBAudioPlayer:
    def __init__(self, root):
        pygame.mixer.init()
        
        self.root = root
        self.root.title("Raspberry Pi USB Speaker Player")
        self.root.geometry("600x400")
        self.root.configure(bg="#f0f0f0")
        
        self.font = ('Arial', 12)
        self.music_file = ""
        self.playlist = []
        self.current_index = 0
        self.paused = False

        self.create_widgets()
        self.setup_usb_audio()

    def setup_usb_audio(self):
        try:
            # 设置USB音频输出设备，numid=3这个命令可以保留
            os.system("amixer cset numid=3 3")
            # 设置USB声卡（card 3）主音量为70%，避免被静音或音量为0
            os.system("amixer -c 3 sset PCM 70%")
            self.status_var.set("USB audio output set and volume set to 70%")
        except Exception as e:
            self.status_var.set(f"USB audio setup failed: {str(e)}")

    def create_widgets(self):
        title_label = tk.Label(self.root, text="Raspberry Pi USB Speaker Player", font=('Arial', 16, 'bold'), bg="#f0f0f0")
        title_label.pack(pady=10)

        playlist_frame = tk.Frame(self.root, bg="#f0f0f0")
        playlist_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)

        playlist_title = tk.Label(playlist_frame, text="Playlist", font=self.font, bg="#f0f0f0")
        playlist_title.pack(anchor=tk.W)

        self.playlist_box = tk.Listbox(playlist_frame, font=self.font, bg="white", selectbackground="#a6a6a6", width=50, height=8)
        self.playlist_box.pack(fill=tk.BOTH, expand=True, side=tk.LEFT, padx=(0, 5))

        scrollbar = ttk.Scrollbar(playlist_frame, orient=tk.VERTICAL, command=self.playlist_box.yview)
        scrollbar.pack(fill=tk.Y, side=tk.RIGHT)
        self.playlist_box.config(yscrollcommand=scrollbar.set)

        control_frame = tk.Frame(self.root, bg="#f0f0f0")
        control_frame.pack(fill=tk.X, padx=20, pady=10)

        volume_frame = tk.Frame(self.root, bg="#f0f0f0")
        volume_frame.pack(fill=tk.X, padx=20, pady=5)

        volume_label = tk.Label(volume_frame, text="Volume:", font=self.font, bg="#f0f0f0")
        volume_label.pack(side=tk.LEFT, padx=(0, 10))

        self.volume_label_var = tk.StringVar(value="70%")
        self.volume_slider = ttk.Scale(volume_frame, from_=0, to=100, orient=tk.HORIZONTAL, length=200, command=self.set_volume)
        self.volume_slider.set(70)
        self.volume_slider.pack(side=tk.LEFT)

        volume_value_label = tk.Label(volume_frame, textvariable=self.volume_label_var, font=self.font, bg="#f0f0f0", width=5)
        volume_value_label.pack(side=tk.LEFT, padx=10)

        ttk.Button(control_frame, text="Add Music", command=self.add_music).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Play", command=self.play_music).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Pause", command=self.pause_music).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Stop", command=self.stop_music).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Next", command=self.next_music).pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="Ready")
        status_label = tk.Label(self.root, textvariable=self.status_var, font=self.font, bg="#f0f0f0", fg="blue")
        status_label.pack(pady=5)

        self.time_var = tk.StringVar(value="00:00 / 00:00")
        time_label = tk.Label(self.root, textvariable=self.time_var, font=self.font, bg="#f0f0f0")
        time_label.pack(pady=5)

        self.playlist_box.bind('<Double-1>', lambda e: self.play_selected())

    def add_music(self):
        file_paths = filedialog.askopenfilenames(
            title="Select Audio Files",
            filetypes=[("Audio Files", "*.mp3 *.wav *.ogg *.flac")]
        )
        for path in file_paths:
            name = os.path.basename(path)
            self.playlist.append(path)
            self.playlist_box.insert(tk.END, name)
        if file_paths:
            self.status_var.set(f"{len(file_paths)} track(s) added")

    def play_music(self):
        if not self.playlist:
            messagebox.showinfo("Info", "No music added")
            return
        if self.paused:
            pygame.mixer.music.unpause()
            self.paused = False
            self.status_var.set(f"Playing: {os.path.basename(self.playlist[self.current_index])}")
        else:
            try:
                self.music_file = self.playlist[self.current_index]
                pygame.mixer.music.load(self.music_file)
                pygame.mixer.music.play()
                self.status_var.set(f"Playing: {os.path.basename(self.music_file)}")
                self.update_time()
            except Exception as e:
                self.status_var.set(f"Playback failed: {str(e)}")

    def pause_music(self):
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.pause()
            self.paused = True
            self.status_var.set("Paused")

    def stop_music(self):
        pygame.mixer.music.stop()
        self.status_var.set("Stopped")
        self.time_var.set("00:00 / 00:00")

    def next_music(self):
        if not self.playlist:
            return
        self.current_index = (self.current_index + 1) % len(self.playlist)
        self.playlist_box.selection_clear(0, tk.END)
        self.playlist_box.selection_set(self.current_index)
        self.playlist_box.see(self.current_index)
        self.paused = False
        self.play_music()

    def play_selected(self):
        selected = self.playlist_box.curselection()
        if selected:
            self.current_index = selected[0]
            self.paused = False
            self.play_music()

    def set_volume(self, value):
        vol = float(value) / 100.0
        pygame.mixer.music.set_volume(vol)
        self.volume_label_var.set(f"{int(float(value))}%")

    def update_time(self):
        if pygame.mixer.music.get_busy():
            current_time = pygame.mixer.music.get_pos() / 1000
            try:
                audio = MutagenFile(self.music_file)
                total_time = audio.info.length
                current_str = time.strftime('%M:%S', time.gmtime(current_time))
                total_str = time.strftime('%M:%S', time.gmtime(total_time))
                self.time_var.set(f"{current_str} / {total_str}")
            except Exception:
                self.time_var.set(f"{time.strftime('%M:%S', time.gmtime(current_time))} / --:--")
            self.root.after(500, self.update_time)
        else:
            self.next_music()

if __name__ == "__main__":
    root = tk.Tk()
    app = USBAudioPlayer(root)
    root.mainloop()
