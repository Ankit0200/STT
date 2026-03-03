import os
import wave
import json
import string
from vosk import Model, KaldiRecognizer, SetLogLevel

# --- Configuration ---
# Path to your Vosk model (Change this to your actual model path!)
# MODEL_PATH = "/Users/ankitdevkota/Desktop/Research_zhou/vosk/vosk-api/vosk-model-small-en-us-0.15"
MODEL_PATH = "/Users/ankitdevkota/Desktop/Research_zhou/vosk/vosk-api/bigger-vosk"

# Folder containing your WAV files (Must be Mono, 16kHz)
AUDIO_FOLDER = "accent_data/recordings_wav"

# The text that is actually spoken in the audio (Ground Truth)
# We normalize it here to match Vosk's output (lowercase, no punctuation)
RAW_GROUND_TRUTH = """
Please call Stella. Ask her to bring these things with her from the store: 
Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob. 
We also need a small plastic snake and a big toy frog for the kids. 
She can scoop these things into three red bags, and we will go meet her Wednesday at the train station.
"""

# --- Helper Functions ---

def normalize_text(text):
    """Converts text to lowercase and removes punctuation."""
    # 1. Lowercase
    text = text.lower()
    # 2. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # 3. Remove extra whitespace
    return " ".join(text.split())

def calculate_wer(reference, hypothesis):
    """
    Calculates Word Error Rate (WER) between reference and hypothesis.
    Returns: (WER percentage, Edit Distance, Reference Length)
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    
    # Distance matrix
    d = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    
    # Initialization
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j
        
    # Computation
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i - 1] == hyp_words[j - 1]:
                cost = 0
            else:
                cost = 1
            
            d[i][j] = min(
                d[i - 1][j] + 1,      # Deletion
                d[i][j - 1] + 1,      # Insertion
                d[i - 1][j - 1] + cost # Substitution
            )
            
    distance = d[len(ref_words)][len(hyp_words)]
    ref_len = len(ref_words)
    
    if ref_len == 0:
        return 100.0 if len(hyp_words) > 0 else 0.0
        
    wer = float(distance) / float(ref_len) * 100
    return wer

# --- Main Logic ---

def main():
    SetLogLevel(-1) # Hide Vosk debug info
    
    print(f"Loading model from: {MODEL_PATH}...")
    if not os.path.exists(MODEL_PATH):
        print("❌ Error: Model path does not exist.")
        return

    model = Model(MODEL_PATH)
    
    # Prepare Ground Truth
    ground_truth = normalize_text(RAW_GROUND_TRUTH)
    print("\n--- Ground Truth (Normalized) ---")
    print(ground_truth)
    print("---------------------------------\n")

    scores = []

    # Loop through files
    for filename in os.listdir(AUDIO_FOLDER):
        if not filename.endswith(".wav"):
            continue
            
        filepath = os.path.join(AUDIO_FOLDER, filename)
        
        # Open Wave File
        wf = wave.open(filepath, "rb")
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
            print(f"⚠️ Skipping {filename}: Audio must be WAV format mono PCM.")
            continue
            
        rec = KaldiRecognizer(model, wf.getframerate())
        
        print(f"Processing {filename}...")
        
        # Transcribe
        results = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                part = json.loads(rec.Result())
                results.append(part.get("text", ""))
        
        final_part = json.loads(rec.FinalResult())
        results.append(final_part.get("text", ""))
        
        # Combine and Normalize Hypothesis
        hypothesis = " ".join(results)
        hypothesis = normalize_text(hypothesis)
        
        # Calculate Accuracy
        wer_score = calculate_wer(ground_truth, hypothesis)
        scores.append(wer_score)
        
        print(f"   ➜ WER: {wer_score:.2f}%")
        print(f"   ➜ Transcribed: {hypothesis[:50]}... [truncated]") 
        print("-" * 30)

    # Final Average
    if scores:
        avg_wer = sum(scores) / len(scores)
        print(f"\n✅ EXPERIMENT COMPLETE")
        print(f"Total Files: {len(scores)}")
        print(f"Average WER: {avg_wer:.2f}% (Lower is better)")
    else:
        print("\n❌ No WAV files processed.")

if __name__ == "__main__":
    main()