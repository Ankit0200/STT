#!/usr/bin/env python3
"""
Simple example: transcribe a WAV file using the Vosk speech recognition model.
Usage: python test_simple.py [path/to/audio.wav]
If no path is given, uses test.wav in this directory.
"""

# --- Imports ---
import wave   # Read WAV audio files
import sys    # Command-line arguments (e.g. path to WAV)
import os     # Path handling (e.g. default test.wav path)
import json   # Vosk returns results as JSON strings; we parse them

from vosk import Model, KaldiRecognizer, SetLogLevel

# --- Logging ---
# SetLogLevel(0) = normal; use -1 to hide Vosk's internal debug messages
SetLogLevel(0)

# --- Open the audio file ---
# Use first command-line argument as WAV path, or default to test.wav in this folder
wav_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "test.wav")
# Open the WAV file in read-binary mode
wf = wave.open(wav_path, "rb")
print(f"--- Audio File Properties ---")
print(f"Channels: {wf.getnchannels()} (1 = Mono, 2 = Stereo)")
print(f"Sample Width: {wf.getsampwidth()} bytes ({wf.getsampwidth() * 8} bits)")
print(f"Frame Rate: {wf.getframerate()} Hz")
print(f"Compression: {wf.getcomptype()}")
print(f"Total Frames: {wf.getnframes()}")
print(f"Duration: {wf.getnframes() / wf.getframerate():.2f} seconds")
print(f"-----------------------------")


# Vosk expects: 1 channel (mono), 2 bytes per sample (16-bit), uncompressed PCM
if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
    print("Audio file must be WAV format mono PCM.")
    sys.exit(1)     

# --- Load the speech recognition model ---
# Model is the acoustic + language model; path points to the unpacked model folder
# model = Model(model_path="/Users/ankitdevkota/Desktop/Research_zhou/vosk/vosk-api/bigger-vosk")
model=Model(model_path="/Users/ankitdevkota/Desktop/Research_zhou/vosk/vosk-api/vosk-model-small-en-us-0.15")
# Other ways to load: Model(lang="en-us") or Model(model_name="vosk-model-en-us-0.21")

# --- Create the recognizer ---
# KaldiRecognizer does the actual speech-to-text; it needs the model and the audio sample rate (frames per second)
rec = KaldiRecognizer(model, wf.getframerate())
# SetWords(True): include word-level timing/confidence in results
rec.SetWords(True)
# SetPartialWords(True): include word-level info in partial (in-progress) results too
rec.SetPartialWords(True)

# List to store each final phrase so we can print the full transcript at the end
full_transcript = []

# --- Process the audio in chunks ---
# We read 4000 frames at a time and feed them to the recognizer
while True:
    # Read next chunk of raw audio b
    # ytes (4000 frames)
    data = wf.readframes(4000)
    print(f"Raw bytes: {data[:50]}")
    
    # No more data = end of file; exit the loop
    if len(data) == 0:
        break
    # AcceptWaveform returns True when the recognizer has finished a phrase (e.g. after a pause)
    if rec.AcceptWaveform(data):
        # Get the final result for that phrase (JSON string), then parse it
        result = json.loads(rec.Result())
        # Extract the recognized text; .get("text", "") avoids KeyError if empty
        text = result.get("text", "").strip()
        if text:
            print(f"[FINAL] {text}")
            full_transcript.append(text)
    else:
        # Recognizer is still in the middle of a phrase; get the partial (in-progress) result
        partial = json.loads(rec.PartialResult())
        partial_text = partial.get("partial", "").strip()
        if partial_text:
            print(f"[partial] {partial_text}")

# --- Get any remaining audio after the last chunk ---
# FinalResult() returns text that was recognized but not yet emitted (no more AcceptWaveform)
final = json.loads(rec.FinalResult())
final_text = final.get("text", "").strip()
if final_text:
    print(f"[FINAL] {final_text}")
    full_transcript.append(final_text)

# --- Print the complete transcript ---
print()
print("--- FULL TRANSCRIPT ---")
# Join all final phrases with spaces, or show a message if nothing was recognized
print(" ".join(full_transcript) if full_transcript else "(no speech recognized)")
print("------------------------")
