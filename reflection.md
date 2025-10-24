- Preprocessing: How did your preprocessing (normalisation and noise reduction) affect the accuracy of your transcription? Provide before/after confidence scores or error rates.
Preprocessing significantly improved transcription quality, achieving an SNR of 75.31 dB and API confidence of 84.69%. The noise reduction and normalization contributed to the HIGH overall confidence score of 91.03%. However, preprocessing couldn't overcome model limitations with uncommon names like "Andrei Joakishu," which was transcribed incorrectly.

- PII Detection: What challenges did you encounter when detecting and redacting personally identifiable information? Were any false positives or false negatives observed?
The dual regex/NER approach successfully detected 4 PII instances including a credit card and person names. Main challenge was a false positive where "AI" was flagged as a geopolitical entity. The name transcription error (Whisper base model inaccuracy) was correctly redacted despite being wrong, showing PII detection worked on the transcribed output but couldn't fix upstream errors.

- Confidence Scoring: Which confidence factor (API score, SNR, or perplexity) proved most reliable in your experiments? Explain why, referencing your combined scores.
API confidence (50% weight) proved most reliable as it directly measures transcription certainty at the word level. Despite exceptional SNR (75.31 dB), transcription errors still occurred, showing audio quality doesn't guarantee accuracy. Perplexity (1.262) indicated consistent confidence but didn't prevent errors. The 50-30-20 weighting appropriately prioritizes direct model output over derived metrics.

- Production Considerations: If you were deploying this pipeline in a production application, what improvements would you make? Consider scalability, security, and user experience.
Key improvements needed: (1) Asynchronous processing with task queues for scalability, (2) Encryption for PII data and GDPR compliance, (3) Real-time progress feedback via WebSockets, (4) Interactive correction UI for users to fix errors, and (5) Comprehensive monitoring with Prometheus/Grafana. Model optimization using quantized versions and GPU batching would improve throughput 3-5x.

