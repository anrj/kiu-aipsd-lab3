"""
Audio Pipeline for Lab 3: process an audio file, perform STT, multi-factor confidence scoring,
PII redaction, summarization, TTS generation, and audit logging.

Uses open-source alternatives:
- Whisper for STT
- gTTS for text-to-speech (no complex dependencies)
- spaCy for NER
- Transformers for summarization
"""

import os
import json
import datetime
import re
import warnings
from typing import Tuple, List

# Audio processing
import librosa
import numpy as np
import soundfile as sf
from pydub import AudioSegment
import noisereduce as nr

# Speech recognition
import whisper

# NLP
import spacy
from transformers import pipeline

# TTS
from gtts import gTTS

warnings.filterwarnings('ignore')


def load_env(env_path: str = ".env") -> None:
    """
    Load environment variables from the given path (deprecated - kept for compatibility).
    
    Parameters:
        env_path (str): Path to the .env file.
    """
    # This function is kept for compatibility but no longer required
    pass


def preprocess_audio(input_path: str, output_path: str) -> str:
    """
    Preprocess an audio file by normalizing volume and removing noise.
    
    Parameters:
        input_path (str): Path to the raw input audio file.
        output_path (str): Path to save the processed audio file.
    
    Returns:
        str: Path to the processed audio file.
    """
    print(f"Preprocessing audio: {input_path}")
    
    # Load audio file
    audio, sr = librosa.load(input_path, sr=16000)
    
    # Perform noise reduction
    reduced_noise = nr.reduce_noise(y=audio, sr=sr, stationary=True)
    
    # Normalize audio
    normalized = librosa.util.normalize(reduced_noise)
    
    # Save preprocessed audio
    sf.write(output_path, normalized, sr)
    print(f"Preprocessed audio saved to: {output_path}")
    
    return output_path


def transcribe_audio(audio_path: str, model_size: str = "base") -> Tuple[str, List]:
    """
    Transcribe audio using OpenAI Whisper.
    
    Parameters:
        audio_path (str): Path to the preprocessed audio file.
        model_size (str): Whisper model size (tiny, base, small, medium, large)
    
    Returns:
        Tuple[str, List]: A tuple containing the transcript string and a list of word info objects.
    """
    print(f"Transcribing audio using Whisper ({model_size} model)...")
    
    # Load Whisper model
    model = whisper.load_model(model_size)
    
    # Transcribe with word timestamps
    result = model.transcribe(audio_path, word_timestamps=True, language="en")
    
    transcript = result["text"]
    
    # Extract word-level information
    words = []
    if "segments" in result:
        for segment in result["segments"]:
            if "words" in segment:
                for word_info in segment["words"]:
                    words.append({
                        "word": word_info.get("word", "").strip(),
                        "confidence": word_info.get("probability", 0.9),  # Whisper provides probability
                        "start_time": word_info.get("start", 0),
                        "end_time": word_info.get("end", 0)
                    })
    
    print(f"Transcription complete. Transcript length: {len(transcript)} characters")
    return transcript, words


def calculate_snr(audio_path: str) -> float:
    """
    Compute the signal-to-noise ratio (SNR) of the audio.
    
    Parameters:
        audio_path (str): Path to the audio file.
    
    Returns:
        float: Estimated SNR in decibels.
    """
    print("Calculating SNR...")
    
    # Load audio
    audio, sr = librosa.load(audio_path, sr=16000)
    
    # Split audio into frames
    frame_length = int(0.025 * sr)  # 25ms frames
    hop_length = int(0.010 * sr)    # 10ms hop
    
    # Calculate energy for each frame
    frames = librosa.util.frame(audio, frame_length=frame_length, hop_length=hop_length)
    energy = np.sum(frames ** 2, axis=0)
    
    # Estimate noise (bottom 10% of energy)
    noise_threshold = np.percentile(energy, 10)
    noise_frames = energy[energy <= noise_threshold]
    signal_frames = energy[energy > noise_threshold]
    
    if len(noise_frames) == 0 or len(signal_frames) == 0:
        return 20.0  # Default reasonable SNR
    
    # Calculate SNR
    signal_power = np.mean(signal_frames)
    noise_power = np.mean(noise_frames)
    
    if noise_power == 0:
        return 40.0  # Very high SNR
    
    snr_db = 10 * np.log10(signal_power / noise_power)
    print(f"SNR: {snr_db:.2f} dB")
    
    return float(snr_db)


def calculate_perplexity(word_confidences: List[float]) -> float:
    """
    Compute a perplexity-like metric from a list of word confidences.
    
    Parameters:
        word_confidences (List[float]): List of confidence scores for each word.
    
    Returns:
        float: Perplexity score (lower means more confident).
    """
    if not word_confidences:
        return float("inf")
    
    # Filter out zero confidences
    valid_confidences = [c for c in word_confidences if c > 0]
    
    if not valid_confidences:
        return float("inf")
    
    # Calculate geometric mean and invert
    log_sum = sum(np.log(c) for c in valid_confidences)
    geometric_mean = np.exp(log_sum / len(valid_confidences))
    perplexity = 1.0 / geometric_mean
    
    print(f"Perplexity: {perplexity:.4f}")
    return float(perplexity)


def multi_factor_confidence(api_confidence: float, snr: float, perplexity: float) -> Tuple[float, str]:
    """
    Combine multiple confidence factors into a single score and label.
    
    Parameters:
        api_confidence (float): Confidence from the speech API.
        snr (float): SNR score in dB.
        perplexity (float): Perplexity score.
    
    Returns:
        Tuple[float, str]: Combined score and a text label (e.g. 'HIGH', 'MEDIUM', 'LOW').
    """
    # Normalize SNR to 0-1 range (assume SNR between 0 and 40 dB)
    snr_normalized = np.clip(snr / 40.0, 0, 1)
    
    # Normalize perplexity to 0-1 range (assume perplexity between 1 and 5)
    perplexity_normalized = 1.0 - np.clip((perplexity - 1.0) / 4.0, 0, 1)
    
    # Weighted average
    weights = {
        'api': 0.5,
        'snr': 0.3,
        'perplexity': 0.2
    }
    
    combined = (
        weights['api'] * api_confidence +
        weights['snr'] * snr_normalized +
        weights['perplexity'] * perplexity_normalized
    )
    
    # Determine label
    if combined >= 0.8:
        label = "HIGH"
    elif combined >= 0.6:
        label = "MEDIUM"
    else:
        label = "LOW"
    
    print(f"Combined confidence: {combined:.4f} ({label})")
    return float(combined), label


def redact_pii(text: str) -> Tuple[str, List[dict]]:
    """
    Redact personally identifiable information from the transcript.
    
    Parameters:
        text (str): The raw transcript.
    
    Returns:
        Tuple[str, List[dict]]: The redacted transcript and a list describing each redaction.
    """
    print("Redacting PII...")
    
    redacted = text
    redactions = []
    
    # Regex patterns for common PII
    patterns = {
        'EMAIL': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'PHONE': r'\b(?:\+?1[-.]?)?\(?([0-9]{3})\)?[-.]?([0-9]{3})[-.]?([0-9]{4})\b',
        'SSN': r'\b\d{3}-\d{2}-\d{4}\b',
        'CREDIT_CARD': r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
    }
    
    # Apply regex redactions
    for pii_type, pattern in patterns.items():
        matches = re.finditer(pattern, redacted)
        for match in matches:
            original = match.group()
            redactions.append({
                'type': pii_type,
                'original': original,
                'position': match.span()
            })
            redacted = redacted.replace(original, f'[{pii_type}]')
    
    # NER-based redaction using spaCy
    try:
        nlp = spacy.load("en_core_web_sm")
        doc = nlp(redacted)
        
        for ent in doc.ents:
            if ent.label_ in ['PERSON', 'ORG', 'GPE', 'DATE']:
                redactions.append({
                    'type': ent.label_,
                    'original': ent.text,
                    'position': (ent.start_char, ent.end_char)
                })
                redacted = redacted.replace(ent.text, f'[{ent.label_}]')
    except Exception as e:
        print(f"Warning: NER redaction failed: {e}")
    
    print(f"Redacted {len(redactions)} PII instances")
    return redacted, redactions


def summarize_text(text: str, max_sentences: int = 3) -> str:
    """
    Create a short summary of the transcript using a transformer model.
    
    Parameters:
        text (str): The full transcript.
        max_sentences (int): Maximum number of sentences to include.
    
    Returns:
        str: Summarized text.
    """
    print("Generating summary...")
    
    # If text is too short, return as is
    if len(text.split()) < 30:
        return text
    
    try:
        # Use transformers summarization pipeline
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        
        # Split into chunks if text is too long
        max_chunk_length = 1024
        words = text.split()
        
        if len(words) > max_chunk_length:
            text = ' '.join(words[:max_chunk_length])
        
        summary = summarizer(text, max_length=130, min_length=30, do_sample=False)
        result = summary[0]['summary_text']
        
    except Exception as e:
        print(f"Summarization failed, using fallback: {e}")
        # Fallback: take first N sentences
        sentences = text.split(". ")
        result = ". ".join(sentences[:max_sentences]).strip()
        if not result.endswith('.'):
            result += '.'
    
    print(f"Summary generated ({len(result)} characters)")
    return result


def synthesize_speech(text: str, output_path: str, voice_name: str = "en") -> str:
    """
    Generate speech audio from text using Google Text-to-Speech (gTTS).
    
    Parameters:
        text (str): Text to convert into speech.
        output_path (str): Path to write the audio output.
        voice_name (str): Language code (e.g., 'en', 'en-us', 'en-uk').
    
    Returns:
        str: Path to the generated audio file.
    """
    print("Synthesizing speech...")
    
    try:
        # Generate speech using gTTS
        tts = gTTS(text=text, lang='en', slow=False)
        
        # Save to file
        tts.save(output_path)
        
        print(f"Speech synthesis complete: {output_path}")
        
    except Exception as e:
        print(f"TTS failed: {e}")
        print("Creating placeholder audio file...")
        # Create a silent audio file as placeholder
        silence = AudioSegment.silent(duration=1000)
        silence.export(output_path, format="mp3")
    
    return output_path


def write_audit_log(log_data: dict, log_path: str) -> None:
    """
    Write a structured audit log to disk.
    
    Parameters:
        log_data (dict): Dictionary containing metadata about the run.
        log_path (str): Path to the audit log file.
    """
    print(f"Writing audit log to {log_path}...")
    
    with open(log_path, 'a') as f:
        json.dump(log_data, f)
        f.write('\n')
    
    print("Audit log written successfully")


def main(input_audio_path: str = "audio_samples/test_audio.mp3"):
    """
    Main entry point for the pipeline. Orchestrates all processing steps.
    
    Parameters:
        input_audio_path (str): Path to the input audio file. 
                               Defaults to "audio_samples/test_audio.mp3"
    """
    print("=" * 60)
    print("Audio Processing Pipeline Started")
    print("=" * 60)
    
    if not os.path.exists(input_audio_path):
        print(f"ERROR: Input file not found: {input_audio_path}")
        return
    
    print(f"Processing: {input_audio_path}")
    
    try:
        # Step 1: Preprocess audio
        processed_audio = preprocess_audio(input_audio_path, "processed_audio.wav")
        
        # Step 2: Transcribe audio
        transcript, words = transcribe_audio(processed_audio, model_size="base")
        
        # Step 3: Calculate confidence metrics
        word_confidences = [w.get("confidence", 0.0) for w in words]
        avg_api_confidence = np.mean(word_confidences) if word_confidences else 0.0
        
        snr_value = calculate_snr(processed_audio)
        perplexity_value = calculate_perplexity(word_confidences)
        
        # Step 4: Multi-factor confidence
        combined_score, level = multi_factor_confidence(avg_api_confidence, snr_value, perplexity_value)
        
        # Step 5: Redact PII
        redacted_text, redactions = redact_pii(transcript)
        
        # Step 6: Summarize
        summary = summarize_text(redacted_text)
        
        # Step 7: Text-to-speech
        summary_audio = synthesize_speech(summary, "output_summary.mp3")
        
        # Step 8: Prepare audit data
        log_data = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "input_file": input_audio_path,
            "processed_file": processed_audio,
            "transcript_length": len(transcript),
            "word_count": len(words),
            "api_confidence": float(avg_api_confidence),
            "snr": float(snr_value),
            "perplexity": float(perplexity_value),
            "combined_score": float(combined_score),
            "confidence_level": level,
            "redactions_count": len(redactions),
            "redactions": redactions,
            "summary_length": len(summary)
        }
        
        # Write audit log
        write_audit_log(log_data, "audit.log")
        
        # Write transcript and summary to files
        with open("output_transcript.txt", "w", encoding="utf-8") as f:
            f.write(f"Original Transcript:\n{transcript}\n\n")
            f.write(f"Redacted Transcript:\n{redacted_text}\n")
        
        with open("output_summary.txt", "w", encoding="utf-8") as f:
            f.write(summary)
        
        # Print results summary
        print("\n" + "=" * 60)
        print("Processing Complete!")
        print("=" * 60)
        print(f"Transcript: output_transcript.txt ({len(transcript)} chars)")
        print(f"Summary: output_summary.txt ({len(summary)} chars)")
        print(f"Summary Audio: {summary_audio}")
        print(f"Audit Log: audit.log")
        print(f"Confidence Level: {level} ({combined_score:.4f})")
        print(f"PII Redactions: {len(redactions)}")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nERROR: Pipeline failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()