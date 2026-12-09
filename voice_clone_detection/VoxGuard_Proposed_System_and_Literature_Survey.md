# VoxGuard: Voice Clone Detection and Impersonation Response System

## 1. Background and Problem Definition

Voice cloning has advanced through artificial intelligence, deep learning, speech synthesis, and generative models. Modern systems can produce realistic speech from short audio samples [1]. These capabilities support accessibility and natural human-computer interaction, but also create security and privacy risks. Voice-cloning impersonation can be used to imitate a legitimate speaker, deceive people, attempt to bypass voice-based authentication, or support social-engineering attacks [1].

This project studies a defensive system that analyzes suspicious audio for synthetic-speech cues and, where a speaker profile is available, provides separate speaker-similarity evidence. The output is intended to inform a human security workflow; it does not establish identity or autonomously block real calls or transactions.

### 1.1 Taxonomy of Audio Forgeries

```text
                         Taxonomy of Audio Forgeries
                                      |
                  +-------------------+-------------------+
                  |                                       |
        Conventional forgeries                   Synthetic / AI forgeries
                  |                                       |
      +-----------+-----------+                +----------+-----------+
      |           |           |                |          |           |
  Copy-move   Splicing   Frame insertion/     TTS    Voice conversion  AI audio
                          deletion                                      generation
      |
  Transcoding / re-compression
```

Conventional forgeries modify or combine recorded material. Synthetic forgeries generate speech or change speaker identity using learned models. These categories can overlap: generated speech may also be edited, recompressed, or transmitted through a lossy channel.

## 2. Literature Survey

### 2.1 AI Voice Synthesis and Detection (Sun et al., 2026)

Sun, Yang, and Lyu (2026) organize modern voice synthesis methods and corresponding detection paradigms.

#### 2.1.1 Synthesis paradigms

1. **Text-to-speech (TTS):** TTS has progressed from parametric and concatenative approaches to autoregressive neural systems such as WaveNet and Tacotron 2, non-autoregressive systems such as FastSpeech, diffusion-based systems such as NaturalSpeech and StyleTTS 2, and neural audio codec language models such as VALL-E, AudioLM, and Voicebox. Recent systems can support zero-shot voice cloning.
2. **Voice conversion (VC):** VC changes the apparent speaker identity of an existing recording while attempting to preserve its linguistic content. Approaches include feature disentanglement, spectral mapping, GANs, VAEs, and zero-shot speaker adaptation.

#### 2.1.2 Features and detection backbones

- **Biophysical and articulatory features** examine vocal-tract characteristics and glottal airflow dynamics.
- **Handcrafted spectral features** include Linear Frequency Cepstral Coefficients (LFCC) and Constant-Q Cepstral Coefficients (CQCC), which can expose spectral artifacts that standard MFCCs may miss.
- **Self-supervised learning encoders** such as Wav2Vec 2.0, HuBERT, and WavLM can be fine-tuned for synthetic-speech classification across benchmark datasets.
- **Proactive watermarking** embeds imperceptible signatures during generation to support later provenance checks.

### 2.2 Conventional Audio Forgery and Signal Forensics (Nasr et al., 2025)

Nasr et al. (2025) consider traditional digital-audio tampering and forensic auditing.

#### 2.2.1 Signal-level tampering

- **Copy-move forgery:** duplicates part of a recording within the same file, potentially changing meaning or concealing speech.
- **Splicing:** joins fragments from different recordings, environments, or devices.
- **Frame insertion or deletion:** adds or removes short time spans, changing rhythm or omitting words.
- **Transcoding and re-compression:** repeatedly encodes audio with lossy formats such as MP3, AAC, or Opus, potentially obscuring editing traces.

#### 2.2.2 Forensic verification methods

- **Electrical Network Frequency (ENF) analysis** uses recorded fluctuations in power-grid frequency to help assess the time and recording context of some indoor audio.
- **Container and file-structure parsing** examines metadata, chunk offsets, and encoder traces in formats such as M4A and Opus, independently of speech acoustics.
- **Spatial-temporal deep learning** uses architectures such as CNNs, LSTMs, and Conformers to learn spectral and temporal patterns associated with tampering boundaries.

### 2.3 Research Gaps

A synthesis of this literature suggests three system-level gaps:

1. **Real-time, low-latency defense:** Many approaches are designed for offline recordings. Large self-supervised encoders can be computationally expensive for live-call or stream monitoring.
2. **Automated prevention and response:** Many systems return a passive class label without connecting the result to alerts, call handling, or secondary verification procedures.
3. **Robustness to channel and compression changes:** Telephony, VoIP codecs, background noise, and microphone differences can reduce detection performance and complicate deployment.

These are design motivations for this project, not claims that the current prototype has already solved them. The present implementation analyzes uploaded clips; real-time streaming and broad channel robustness require additional development and evaluation.

## 3. Proposed System: VoxGuard

### 3.1 Aim

VoxGuard is a voice-security prototype that combines synthetic-speech detection with optional enrolled-speaker comparison and a security response workflow. It aims to help a reviewer decide when a voice-based request should receive independent verification.

### 3.2 Main modules

1. **Audio input and validation:** Accepts supported audio files, enforces a 20 MB upload limit, rejects empty, silent, unreadable, or too-short audio, and prepares a fixed analysis window. The browser interface also supports local recording and preview.
2. **Audio preprocessing and feature extraction:** Loads and normalizes audio, trims silence, prepares the analysis segment, and computes summary and log-mel features used by the trained detector.
3. **Synthetic-speech detector:** Runs Random Forest, calibrated SVM, and CNN models. The current ensemble averages the SVM and CNN fake-class scores and compares the result with a configurable threshold to return `REAL` or `FAKE`, alongside component scores and model-agreement information.
4. **Optional speaker enrollment and verification:** Stores enrollment samples and extracts speaker embeddings for comparison with a selected profile. The current service returns cosine similarity as non-probabilistic evidence and deliberately reports `UNCERTAIN`, because a speaker-verification threshold has not been validated.
5. **Combined analysis:** When usable identity and spoof decisions are available, maps their combination to a cautious security decision. If evidence is missing or uncertain, the result is `INSUFFICIENT_EVIDENCE`. It does not equate a genuine voice with the claimed identity.
6. **Security guidance:** Translates detector or combined-analysis evidence into a risk description and recommends trusted-channel callback or secondary verification for sensitive requests. The current response controls are simulations, not enforcement mechanisms.
7. **History and metrics:** The application includes service and interface components for retaining analysis history and presenting model metrics, subject to backend configuration and available records.

### 3.3 Processing workflow

```text
Audio upload / local recording
             |
             v
File validation and preprocessing
             |
             v
Synthetic-speech detector ---------> REAL / FAKE + component scores
             |                                      |
             | (optional selected profile)          v
             +--> Speaker embedding comparison   Security guidance
                            |                       |
                            v                       v
                 Identity evidence/UNCERTAIN   Verify / hold recommendation
                            |
                            +------> Combined assessment
                                      (when evidence is usable)
```

### 3.4 Decision and response policy

- A `FAKE` detector result raises a high-risk signal and recommends pausing sensitive actions until the speaker is checked through a separate trusted channel.
- A `REAL` result is only a lower synthetic-signal risk; it does not authenticate a speaker.
- An uncertain detector or speaker comparison remains unresolved and calls for independent verification.
- A speaker mismatch alone is not treated as evidence of synthetic speech.
- The prototype presents suggested actions; an authorized human or separately integrated system would make and execute the final decision.

### 3.5 Implementation status and scope

The repository contains a FastAPI detector endpoint (`/predict`) that loads the existing trained model pipeline at startup, plus service modules for speaker enrollment/comparison, combined analysis, security guidance, and history. The React frontend's API client currently targets `/api/...` routes and is explicitly disabled by default; those paths do not match the detector's `/predict` route. Therefore, the frontend and backend still need integration before the website can perform end-to-end detection. The upload detector currently returns `REAL` or `FAKE`; it does not yet implement a calibrated `UNCERTAIN` decision for the detector itself.

The current system is file-based, not real-time. Its stated 20 MB upload limit and fixed-duration processing window describe the prototype, not a live-call service-level guarantee. Speaker identity decisions remain uncertain until an operating threshold is validated on suitable enrollment and evaluation data. Model quality and robustness must be reported against clearly defined held-out and cross-channel evaluations rather than assumed from the architecture.

### 3.6 Evaluation plan

Evaluate the detector on held-out genuine and synthetic recordings with classwise precision, recall, F1, ROC-AUC, false-positive rate, false-negative rate, calibration, latency, and model-agreement reporting. Test channel robustness with controlled resampling, codec transcoding, background noise, and microphone or telephony conditions. Keep any final test set separate from threshold selection. Evaluate speaker verification with speaker-disjoint data and a documented threshold-selection protocol, reporting false-accept and false-reject rates. Measure end-to-end response time and usability separately from offline model metrics.

### 3.7 Future work

- Connect the React client to implemented backend routes and show clear loading, error, uncertainty, and result states.
- Add calibrated abstention for spoof detection, using validation data and a documented operating point.
- Validate speaker-verification thresholds on representative, speaker-disjoint data before issuing match or mismatch decisions.
- Measure latency and robustness after realistic codec, noise, and channel transformations.
- Explore chunked streaming inference only after a suitable low-latency model and operational safeguards are evaluated.
- Integrate alerts or call holds only through an explicit, authenticated deployment interface with human review and audit logging.
- Consider audio-container forensics, ENF analysis, or provenance watermark checks as separate evidence sources; they are not currently implemented in the core detector described here.

## 4. Conclusion

VoxGuard frames voice-clone detection as one signal in a broader identity-security workflow. Its proposed design combines an existing ensemble spoof detector with optional speaker-profile evidence and cautious verification guidance. The implementation provides a useful file-analysis prototype, while real-time monitoring, validated identity decisions, robust cross-channel performance, and production prevention actions remain future work.

## References

[1] Background source cited in the project problem definition. Complete bibliographic details should be added.

Sun, Yang, and Lyu (2026). Survey on AI voice synthesis and detection. Complete title, venue, pages, and DOI/URL should be added.

Nasr et al. (2025). Survey/framework on conventional audio forgery and signal forensics. Complete author list, title, venue, pages, and DOI/URL should be added.

> Reference details above were retained as supplied in the literature notes. Verify and complete each citation against the original publication before submission.
