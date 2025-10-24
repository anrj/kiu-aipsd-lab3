# Audio Processing Pipeline

## Overview

This pipeline processes audio files through a complete speech-to-text workflow with quality assessment and privacy protection. The system uses OpenAI's Whisper model for transcription, applies noise reduction and normalization preprocessing, detects and redacts personally identifiable information using both regex patterns and named entity recognition, generates summaries using transformer models, and converts summaries back to speech using Google Text-to-Speech. Each processing step is logged with confidence metrics including API scores, signal-to-noise ratio, and perplexity measurements combined into a multi-factor confidence assessment.

## Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Usage

Place your audio file at `audio_samples/test_audio.mp3` and run:

```bash
python scripts/audio_pipeline.py
```
> [!NOTE]
> This pipeline uses Whisper's base model which runs locally on your machine. On first run, it will automatically download the model (1.6GB) and cache it for future use. Requires Python 3.9+ and approximately 2GB of disk space.