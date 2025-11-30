import os
import subprocess
import json
import shutil
import tkinter as tk
from tkinter import filedialog
from PIL import Image
from transformers import pipeline
import glob
import whisper

# -------------------------
# Configuration
# -------------------------
TIME_INTERVAL = 5  # seconds between frames
RESIZE_DIM = (384, 384)  # for faster captioning
HARDCODED_FPS = 29.97
HARDCODED_RESOLUTION = "3840x2160"  # 4K

# -------------------------
# FFmpeg + frame extraction logic
# -------------------------
def run_ffmpeg(cmd, description):
    try:
        print(f"Running: {description}")
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg failed on: {description}")
        print(e)

def get_video_metadata(video_path):
    """Return duration, width, height using ffprobe."""
    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        info = json.loads(result.stdout)

        for stream in info.get("streams", []):
            if stream.get("codec_type") == "video":
                duration = float(stream.get("duration", 0))
                width = int(stream.get("width", 0))
                height = int(stream.get("height", 0))
                return duration, width, height

    except Exception:
        pass

    return 0, 0, 0

def get_debug_file(video_path):
    folder = os.path.dirname(video_path)
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(folder, f"{base_name}_debug.txt")

# -------------------------
# Frame extraction + captioning
# -------------------------
def extract_and_caption(video_path):
    folder = os.path.dirname(video_path)
    debug_file_path = get_debug_file(video_path)

    # Get metadata
    duration, width, height = get_video_metadata(video_path)

    # Write metadata header
    with open(debug_file_path, "w", encoding="utf-8") as f:
        f.write(f"--- Video Metadata ---\n")
        f.write(f"Full path: {video_path}\n")
        f.write(f"Duration: {duration:.3f} seconds\n")
        f.write(f"Resolution: {width}x{height}\n")
        f.write(f"\n")

    # Step 1: Extract frames using FFmpeg
    temp_pattern = os.path.join(folder, "temp_frame_%04d.png")
    cmd_extract = [
        "ffmpeg",
        "-hwaccel", "videotoolbox",
        "-i", video_path,
        "-vf", f"fps=1/{TIME_INTERVAL},scale=1280:720",
        temp_pattern,
        "-hide_banner",
        "-loglevel", "error"
    ]
    run_ffmpeg(cmd_extract, f"Extract frames every {TIME_INTERVAL} seconds")

    # Step 2: Load the captioning model
    captioner = pipeline("image-to-text", model="Salesforce/blip2-opt-2.7b")

    # Step 3: Process each frame and append to DEBUG log
    png_files = sorted(glob.glob(os.path.join(folder, "temp_frame_*.png")))
    with open(debug_file_path, "a", encoding="utf-8") as debug_file:
        debug_file.write("--- Frame Captions ---\n")
        for idx, png_file in enumerate(png_files):
            img = Image.open(png_file).convert("RGB").resize(RESIZE_DIM)
            result = captioner(img)
            caption = result[0].get("generated_text", "")
            timestamp = idx * TIME_INTERVAL
            log_line = f"t={timestamp}s | {os.path.basename(png_file)} | {caption}\n"
            print(log_line.strip())
            debug_file.write(log_line)

            # Delete the frame image immediately
            os.remove(png_file)

# -------------------------
# Whisper transcription with timestamps
# -------------------------
def transcribe_with_whisper(video_path):
    debug_file_path = get_debug_file(video_path)
    model = whisper.load_model("small")  # small model for speed
    result = model.transcribe(video_path, language=None, task="transcribe", verbose=False)

    # Whisper segments contain timestamps
    segments = result.get("segments", [])

    with open(debug_file_path, "a", encoding="utf-8") as debug_file:
        debug_file.write("\n--- Whisper Transcription (with timestamps) ---\n")
        for seg in segments:
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)
            text = seg.get("text", "").strip()
            log_line = f"[{start:.2f}s - {end:.2f}s] {text}\n"
            print(log_line.strip())
            debug_file.write(log_line)

# -------------------------
# Combined start for a single video
# -------------------------
def start_all(video_path):
    print(f"\n=== Processing: {video_path} ===")
    extract_and_caption(video_path)
    transcribe_with_whisper(video_path)
    print(f"=== Completed: {video_path} ===\n")

# -------------------------
# Concatenate all debug files
# -------------------------
def concatenate_debug_files(video_paths):
    if not video_paths:
        return

    # Use the folder of the first video to save the combined file
    folder = os.path.dirname(video_paths[0])
    combined_file_path = os.path.join(folder, "all_videos_debug.txt")

    with open(combined_file_path, "w", encoding="utf-8") as combined_file:
        # Global metadata
        combined_file.write("=== Global Video Settings ===\n")
        combined_file.write(f"Expected Timeline Resolution: {HARDCODED_RESOLUTION}\n")
        combined_file.write(f"Expected Timeline FPS: {HARDCODED_FPS}\n\n")

        # Instructions for ChatGPT
        combined_file.write("=== Instructions for ChatGPT ===\n")
        combined_file.write("Generate an XML timeline compatible with DaVinci Resolve.\n")
        combined_file.write("Place A-roll on Video Track 1 and B-roll on Video Track 2.\n")
        combined_file.write("Preserve file order (ascending by filename).\n")
        combined_file.write("Use file paths and durations listed below.\n\n")

        # Append each per-video debug file
        for video_path in video_paths:
            debug_file_path = get_debug_file(video_path)
            combined_file.write(f"\n=== Video: {os.path.basename(video_path)} ===\n")
            with open(debug_file_path, "r", encoding="utf-8") as f:
                combined_file.write(f.read())

    print(f"\nAll videos concatenated into: {combined_file_path}")

# -------------------------
# Process multiple videos
# -------------------------
def select_videos():
    file_paths = filedialog.askopenfilenames(
        title="Select Video(s)",
        filetypes=[("Video Files", "*.mp4 *.mov *.avi *.mkv")]
    )
    if file_paths:
        video_path_var.set(", ".join(file_paths))
        for video_path in file_paths:
            start_all(video_path)
        concatenate_debug_files(file_paths)

# -------------------------
# UI Setup
# -------------------------
root = tk.Tk()
root.title("Video Captioner + Whisper (Multi-file)")
root.geometry("500x250")

video_path_var = tk.StringVar()

label = tk.Label(root, text="Select one or more videos and click Start", font=("Arial", 12))
label.pack(pady=10)

select_btn = tk.Button(root, text="Select Video(s) and Start", command=select_videos, font=("Arial", 12))
select_btn.pack(pady=5)

path_label = tk.Label(root, textvariable=video_path_var, wraplength=450)
path_label.pack(pady=5)

root.mainloop()
