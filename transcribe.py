import sys
import queue
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# --- CONFIGURATION FOR INTEL i5 / 8GB RAM ---
# We use "distil-large-v3". It is a compressed version of the massive model.
# It runs 6x faster on CPUs but keeps the "Large" model accuracy.
MODEL_NAME = "distil-large-v3" 
DEVICE = "cpu"           # Forced to CPU since no NVIDIA GPU is present
COMPUTE_TYPE = "int8"    # "int8" quantization makes it 4x lighter to fit in 8GB RAM

class LocalTranscriber:
    def __init__(self):
        print(f"🚀 Initializing {MODEL_NAME} on {DEVICE}...")
        print("⚡ Optimizing for Intel i5 (Int8 Quantization)...")
        
        # Loading the model with CPU optimizations
        self.model = WhisperModel(
            MODEL_NAME, 
            device=DEVICE, 
            compute_type=COMPUTE_TYPE,
            cpu_threads=4  # Use 4 cores of your i5
        )
        
        self.q = queue.Queue()
        self.running = True
        print("✅ System Ready. Speak now.")

    def callback(self, indata, frames, time, status):
        """Captures audio from mic and puts it in the queue."""
        if status:
            print(status, file=sys.stderr)
        self.q.put(indata.copy())

    def main_loop(self):
        # Configuration for "Instant" feel
        buffer = []
        SAMPLE_RATE = 16000
        CHUNK_DURATION = 3.0 # Process audio every 3 seconds (Balance for CPU)
        
        # Start Microphone
        with sd.InputStream(callback=self.callback, channels=1, samplerate=SAMPLE_RATE):
            print("\n🔴 LISTENING... (Press Ctrl+C to stop)\n")
            print("-" * 50)
            
            while self.running:
                try:
                    # Collect audio chunks
                    data = self.q.get()
                    buffer.append(data)
                    
                    # Calculate current duration in buffer
                    current_duration = (len(buffer) * len(data)) / SAMPLE_RATE
                    
                    if current_duration >= CHUNK_DURATION:
                        # Convert buffer to the format the model expects
                        audio_np = np.concatenate(buffer, axis=0).flatten().astype(np.float32)
                        
                        # --- TRANSCRIBE ---
                        # vad_filter=True makes it ignore silence/background noise
                        segments, _ = self.model.transcribe(
                            audio_np, 
                            beam_size=1,           # Speed over complex search (crucial for CPU)
                            language="en", 
                            vad_filter=True,       # Don't transcribe silence
                            condition_on_previous_text=False
                        )
                        
                        # Print results
                        text_found = False
                        for segment in segments:
                            sys.stdout.write(f"\r>> {segment.text} ")
                            sys.stdout.flush()
                            text_found = True
                        
                        if text_found:
                            print("") # New line after successful text
                            
                        # Clear buffer to listen for next phrase
                        buffer = []
                        
                except KeyboardInterrupt:
                    self.running = False
                    break

if __name__ == "__main__":
    try:
        app = LocalTranscriber()
        app.main_loop()
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user.")