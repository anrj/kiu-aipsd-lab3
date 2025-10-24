"""
Test script to verify the audio pipeline with sample audio.
Creates a sample audio file for testing if none exists.
"""

import os
import numpy as np
import soundfile as sf
from pydub import AudioSegment
from pydub.generators import Sine


def create_sample_audio(output_path: str = "sample_input.wav", duration: int = 5):
    """
    Create a simple test audio file with a tone.
    
    Parameters:
        output_path (str): Path to save the audio file
        duration (int): Duration in seconds
    """
    print(f"Creating sample audio file: {output_path}")
    
    # Generate a simple sine wave tone
    sample_rate = 16000
    frequency = 440  # A4 note
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    
    # Add some noise
    noise = 0.05 * np.random.randn(len(audio))
    audio = audio + noise
    
    # Save as WAV
    sf.write(output_path, audio, sample_rate)
    print(f"Sample audio created: {output_path} ({duration} seconds)")


def test_individual_functions():
    """Test individual pipeline functions"""
    print("\n" + "="*60)
    print("Testing Individual Functions")
    print("="*60)
    
    # Import the main module
    import audio_pipeline as ap
    
    # Test 1: Create and preprocess audio
    print("\n[Test 1] Preprocessing audio...")
    sample_file = "sample_input.wav"
    if not os.path.exists(sample_file):
        create_sample_audio(sample_file)
    
    processed = ap.preprocess_audio(sample_file, "test_processed.wav")
    print(f"✓ Audio preprocessed: {processed}")
    
    # Test 2: Calculate SNR
    print("\n[Test 2] Calculating SNR...")
    snr = ap.calculate_snr(processed)
    print(f"✓ SNR calculated: {snr:.2f} dB")
    
    # Test 3: Test confidence calculation
    print("\n[Test 3] Testing confidence calculations...")
    test_confidences = [0.9, 0.85, 0.92, 0.88, 0.91]
    perplexity = ap.calculate_perplexity(test_confidences)
    print(f"✓ Perplexity calculated: {perplexity:.4f}")
    
    combined, label = ap.multi_factor_confidence(0.9, 25.0, 1.1)
    print(f"✓ Multi-factor confidence: {combined:.4f} ({label})")
    
    # Test 4: Test PII redaction
    print("\n[Test 4] Testing PII redaction...")
    sample_text = "My email is john.doe@example.com and my phone is 555-123-4567. I live in New York."
    redacted, redactions = ap.redact_pii(sample_text)
    print(f"Original: {sample_text}")
    print(f"Redacted: {redacted}")
    print(f"✓ Found {len(redactions)} PII instances")
    
    # Test 5: Test summarization
    print("\n[Test 5] Testing summarization...")
    long_text = """
    This is a test transcript. It contains multiple sentences.
    The audio processing pipeline performs several important tasks.
    First, it preprocesses the audio to remove noise and normalize volume.
    Then it transcribes the audio using speech recognition.
    After that, it calculates confidence scores and redacts sensitive information.
    Finally, it generates a summary and converts it back to speech.
    """
    summary = ap.summarize_text(long_text.strip(), max_sentences=2)
    print(f"Summary: {summary}")
    print("✓ Summarization complete")
    
    print("\n" + "="*60)
    print("All Individual Tests Passed!")
    print("="*60)


def run_full_pipeline():
    """Run the complete pipeline"""
    print("\n" + "="*60)
    print("Running Full Pipeline")
    print("="*60)
    
    # Check if audio_samples directory exists
    audio_dir = "audio_samples"
    if os.path.exists(audio_dir):
        # Find first audio file in directory
        audio_files = [f for f in os.listdir(audio_dir) 
                      if f.endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg'))]
        
        if audio_files:
            sample_file = os.path.join(audio_dir, audio_files[0])
            print(f"Found audio file: {sample_file}")
        else:
            print(f"No audio files found in {audio_dir}/")
            print("Creating sample audio file...")
            sample_file = "sample_input.wav"
            create_sample_audio(sample_file, duration=10)
    else:
        # Create sample audio if directory doesn't exist
        print(f"Directory {audio_dir}/ not found. Creating sample audio...")
        sample_file = "sample_input.wav"
        create_sample_audio(sample_file, duration=10)
    
    # Import and run main with the audio path
    import audio_pipeline as ap
    ap.main(sample_file)


if __name__ == "__main__":
    import sys
    
    print("Audio Pipeline Test Suite")
    print("="*60)
    
    if len(sys.argv) > 1 and sys.argv[1] == "--full":
        run_full_pipeline()
    else:
        print("Running individual function tests...")
        print("Use --full flag to run complete pipeline\n")
        test_individual_functions()
        
        print("\n" + "="*60)
        print("To test the full pipeline, run:")
        print("  python test_pipeline.py --full")
        print("="*60)
