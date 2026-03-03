import os
import subprocess

# --- Configuration ---
SOURCE_FOLDER = "accent_data/recordings/recordings"   # Your folder with MP3s
OUTPUT_FOLDER = "accent_data/recordings_wav"   # Where to save WAVs
TARGET_SAMPLE_RATE = "16000"       # 16kHz for Vosk

# Create output folder if it doesn't exist
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

print(f"Converting files from '{SOURCE_FOLDER}' to '{OUTPUT_FOLDER}'...")

files = [f for f in os.listdir(SOURCE_FOLDER) if f.endswith(".mp3")]
print(files)

for filename in files:
    mp3_path = os.path.join(SOURCE_FOLDER, filename)
    wav_filename = os.path.splitext(filename)[0] + ".wav"
    wav_path = os.path.join(OUTPUT_FOLDER, wav_filename)

    print(f"Processing: {filename}...")

    # Build the ffmpeg command
    # -i: input file
    # -ac 1: set audio channels to 1 (Mono)
    # -ar 16000: set audio rate to 16kHz
    # -y: overwrite output file if it exists
    command = [
        "ffmpeg", 
        "-i", mp3_path, 
        "-ac", "1", 
        "-ar", TARGET_SAMPLE_RATE, 
        "-y", 
        wav_path
    ]

    try:
        # Run the command and hide the noisy output (capture_output=True)
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Error converting {filename}. Ensure ffmpeg is installed.")
    except FileNotFoundError:
        print("❌ Error: 'ffmpeg' command not found. Please install FFmpeg (brew install ffmpeg).")
        break

print("Done!")