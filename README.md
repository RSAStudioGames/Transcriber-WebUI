# Transcriber-WebUI
A Gradio-based browser interface for transcribing audio.

![screen](https://github.com/user-attachments/assets/caea3afd-a73c-40af-a347-8d57914b1d0f)

# Feature
- Select the backend implementation you want to use between:
   - [openai/whisper](https://github.com/openai/whisper)
   - [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)
   - [Vaibhavs10/insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper)
   - [handy-computer/transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (transcribe.cpp)
- Generate subtitles from various sources, including:
  - Files
  - Youtube
  - Microphone
  - Live Transcription
- Currently supported subtitle formats: 
  - SRT
  - WebVTT
  - LRC
  - TXT (no timestamps included)
- Speech to Text Translation to English
- Text to Text Translation
  - Translate subtitle files using Facebook NLLB models
  - Translate subtitle files using DeepL API
- Pre-processing audio input with [Silero VAD](https://github.com/snakers4/silero-vad).
- Pre-processing audio input to separate BGM with [UVR](https://github.com/Anjok07/ultimatevocalremovergui). 
- Post-processing with speaker diarization using the [pyannote](https://huggingface.co/pyannote/speaker-diarization-3.1) model.
   - To download the pyannote model, you need to have a Huggingface token and manually accept their terms in the pages below.
      1. https://huggingface.co/pyannote/speaker-diarization-3.1
      2. https://huggingface.co/pyannote/segmentation-3.0

### Pipeline Diagram
![Transcription Pipeline](https://github.com/user-attachments/assets/1d8c63ac-72a4-4a0b-9db0-e03695dcf088)

# Installation and Running

## Prerequisite
To run this WebUI, you need to have `git`, `3.10 <= python <= 3.12`, `FFmpeg`.

Please follow the links below to install the necessary software:
- git : [https://git-scm.com/downloads](https://git-scm.com/downloads)
- python : [https://www.python.org/downloads/](https://www.python.org/downloads/) **`3.10 ~ 3.12` is recommended.** 
- FFmpeg :  [https://ffmpeg.org/download.html](https://ffmpeg.org/download.html)
- CUDA 12.9 : [https://developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads)

## Installation Using the Script Files

1. git clone this repository
```shell
git clone https://github.com/jhj0517/Whisper-WebUI.git
```
2. Run `cd Whisper-WebUI`, then `uv venv --python 3.12` and `uv pip install -r requirements.txt`.
3. Start the WebUI with `uv run app.py`.

# VRAM Usages
Using a 20 minute interview as a benchmark running on a GTX 1080Ti.

| Model | Precision | Beam size | Time  | Max. GPU memory | Max. CPU memory |
|-------------------|-----------|-----------|-------|-----------------|-----------------|
| Cohere Transcribe 2 Nano | BF16 | N/A | 11.29s | 1,316 MiB | 678 MiB |
| Cohere Transcribe 2 | BF16 | N/A | 31.47s | 4,606 MiB | 678 MiB |
| Whisper large-v3-turbo | INT8/FP32 | 4 | 36.04s | 1,238 MiB | 1,775 MiB |

## TODO🗓

- [x] Add DeepL API translation
- [x] Add NLLB Model translation
- [x] Integrate with faster-whisper
- [x] Integrate with insanely-fast-whisper
- [x] Integrate with whisperX (Only speaker diarization part)
- [x] Add background music separation pre-processing with [UVR](https://github.com/Anjok07/ultimatevocalremovergui)  
- [x] Add fast api script
- [x] Support real-time transcription for microphone
- [ ] Add CLI usages
