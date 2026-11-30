# Starter Local AI Spaces Catalog

LocalSpace ships with **10 curated, verified open-source AI/ML Spaces** spanning LLMs, image generation, video animation, speech-to-text, text-to-speech, music creation, audio stem separation, image upscaling/cutouts, and 3D mesh reconstruction.

All recipes live in [`src/localspace/recipes/builtin/`](../src/localspace/recipes/builtin/) and can be inspected at any time with `localspace info <space-id>`.

---

## 1. `llama-cpp` — llama.cpp Studio
- **Category:** 💬 LLMs & Chat · **Upstream:** [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) · **License:** MIT
- **Install Strategy:** `github_release` — dynamically downloads the newest `b<num>` prebuilt CUDA (with companion `cudart` libraries) or CPU binary for Linux/Windows. **Zero compiler needed.**
- **Requirements:** Min 0 GB VRAM (CPU-fast) · Rec 6 GB VRAM · Min 4 GB RAM · ~3 GB Disk.
- **Auto-Tuned Tier Flags:**
  - `cpu`: `-ngl 0 -c 4096`
  - `low`: `-ngl 24 -c 4096`
  - `medium`: `-ngl 99 -c 8192`
  - `high`: `-ngl 99 -c 16384`
  - `ultra`: `-ngl 99 -c 32768`
- **Curated Models (Auto-Selected by Tier):**
  - `qwen25-1.5b-q4` (`1.1 GB`) — Default for `cpu`
  - `qwen25-3b-q4` (`2.1 GB`) — Default for `low`
  - `qwen25-7b-q4` (`4.7 GB`) — Default for `medium`, `high`
  - `qwen25-14b-q4` (`9.0 GB`) — Default for `ultra`
- **Launch Modes:**
  - `terminal_chat` (default): Built-in streaming Terminal Chat modal backed by `llama-server`'s OpenAI API.
  - `webui`: Managed `llama-server` with its built-in modern browser chat UI (default port `8080`).

---

## 2. `comfyui` — ComfyUI
- **Category:** 🧩 Image & Video Generation · **Upstream:** [`comfyanonymous/ComfyUI`](https://github.com/comfyanonymous/ComfyUI) · **License:** GPL-3.0
- **Install Strategy:** `python_git` — Isolated `uv` Python `3.12` + hardware-matched PyTorch + filtered `requirements.txt`.
- **Requirements:** Min 4 GB VRAM · Rec 8 GB VRAM · Min 8 GB RAM · ~8 GB Disk (CPU fallback supported).
- **Auto-Tuned Tier Flags:** `cpu` → `--cpu`, `low` → `--lowvram`, `medium`/`high` → `--normalvram`, `ultra` → `--highvram`.
- **Optional Starter Checkpoints:**
  - `sdxl-turbo` (`6.9 GB`, `stabilityai/sdxl-turbo`) — Default for `medium`/`high`/`ultra`
  - `sd15-pruned` (`2.1 GB`, `Comfy-Org/stable-diffusion-v1-5-archive`) — Default for `cpu`/`low`
- **Launch Modes:** `webui` (default port `8188`).

---

## 3. `fooocus` — Fooocus SDXL
- **Category:** 🎨 Image Generation · **Upstream:** [`lllyasviel/Fooocus`](https://github.com/lllyasviel/Fooocus) · **License:** GPL-3.0
- **Install Strategy:** `python_git` — Isolated `uv` Python `3.10` + hardware-matched PyTorch & ONNX Runtime + filtered `requirements_versions.txt`.
- **Requirements:** Min 4 GB VRAM · Rec 8 GB VRAM · Min 8 GB RAM · ~10 GB Disk.
- **Auto-Tuned Tier Flags:** `cpu` → `--always-cpu --disable-xformers`, `low` → `--always-low-vram --disable-xformers`, `medium` → `--disable-xformers`, `ultra` → `--always-high-vram`.
- **Models:** Auto-downloads its default JuggernautXL checkpoint (~6.6 GB) on first run.
- **Launch Modes:** `webui` (default port `7865`).

---

## 4. `faster-whisper` — Faster-Whisper
- **Category:** 🎙 Speech-to-Text · **Upstream:** [`SYSTRAN/faster-whisper`](https://github.com/SYSTRAN/faster-whisper) · **License:** MIT
- **Install Strategy:** `python_pkg` — Isolated `uv` Python `3.11` + `faster-whisper` (CTranslate2) + `gradio` + auto-bootstrapped portable `ffmpeg` + bundled `faster_whisper_runner.py`.
- **Requirements:** Min 0 GB VRAM (CPU-fast) · Rec 4 GB VRAM · Min 4 GB RAM · ~2 GB Disk.
- **Auto-Tuned Tier Flags:** `cpu` → `--device cpu --compute-type int8`, `low` → `--device cuda --compute-type int8_float16`, `medium`/`high`/`ultra` → `--device cuda --compute-type float16`.
- **Curated Models:** `whisper-small` (`0.5 GB`, CPU/low default) & `whisper-large-v3-turbo` (`1.6 GB`, medium+ default).
- **Launch Modes:**
  - `terminal` (default): Native Terminal Transcriber exporting `.txt`, `.srt`, or `.vtt` into `~/.localspace/outputs/faster-whisper/`.
  - `webui`: Local Gradio drag-and-drop transcription studio (default port `7861`).

---

## 5. `kokoro-tts` — Kokoro-82M TTS
- **Category:** 🗣 Voice & TTS · **Upstream:** [`hexgrad/kokoro`](https://github.com/hexgrad/kokoro) / [`thewh1teagle/kokoro-onnx`](https://github.com/thewh1teagle/kokoro-onnx) · **License:** Apache-2.0
- **Install Strategy:** `python_pkg` — Isolated `uv` Python `3.11` + hardware-matched ONNX Runtime + `kokoro-onnx` + `soundfile` + `gradio` + bundled `kokoro_tts_runner.py`.
- **Requirements:** Min 0 GB VRAM (CPU-fast) · Min 2 GB RAM · ~1 GB Disk.
- **Curated Models:** `kokoro-v1-int8` (`88 MB`, CPU/low default), `kokoro-v1-fp32` (`310 MB`, GPU default), `kokoro-voices` (`27 MB`, auto-fetched on first run).
- **Launch Modes:**
  - `terminal` (default): Native Terminal Voice Studio synthesizing 24 kHz `.wav` files with live Unicode amplitude waveform preview.
  - `webui`: Local Gradio Voice Studio (default port `7862`).

---

## 6. `ace-step` — ACE-Step 1.5 Music
- **Category:** 🎵 Music Generation · **Upstream:** [`ACE-Step/ACE-Step-1.5`](https://github.com/ACE-Step/ACE-Step-1.5) · **License:** MIT
- **Install Strategy:** `python_git` (`editable_no_deps: true`) — Isolated `uv` Python `3.11` + hardware-matched PyTorch installed *before* editable no-deps installation so upstream's hardcoded `cu128` pin never breaks CUDA 12.4/12.6 or CPU hosts + portable `ffmpeg`.
- **Requirements:** Min 4 GB VRAM · Rec 12 GB VRAM · Min 12 GB RAM · ~12 GB Disk.
- **Auto-Tuned Tier Flags:** `cpu` → `--device cpu`, `low`/`medium`/`high` → `--offload_to_cpu true`, `ultra` → full GPU resident.
- **Launch Modes:** `webui` (default port `7866`).

---

## 7. `demucs` — Demucs Stem Separator
- **Category:** 🎚 Audio Processing · **Upstream:** [`adefossez/demucs`](https://github.com/adefossez/demucs) · **License:** MIT
- **Install Strategy:** `python_pkg` — Isolated `uv` Python `3.11` + hardware-matched `torch`/`torchaudio` + `demucs` + `soundfile` + portable `ffmpeg` + bundled `demucs_runner.py`.
- **Requirements:** Min 0 GB VRAM (CPU-fast) · Rec 4 GB VRAM · Min 4 GB RAM · ~2 GB Disk.
- **Launch Modes:** `terminal` (default) — Separate tracks into 4 stems (`htdemucs`, `htdemucs_ft`), 6 stems including guitar/piano (`htdemucs_6s`), or karaoke vocals-only (`--two-stems vocals`) exported as WAV, MP3, or FLAC.

---

## 8. `liveportrait` — LivePortrait
- **Category:** 🎬 Video & Animation · **Upstream:** [`KlingAIResearch/LivePortrait`](https://github.com/KlingAIResearch/LivePortrait) · **License:** MIT
- **Install Strategy:** `python_git` — Isolated `uv` Python `3.10` + hardware-matched PyTorch & ONNX Runtime (avoids upstream's hardcoded `onnxruntime-gpu==1.18.0` failure on CPU/newer CUDA) + portable `ffmpeg`.
- **Requirements:** Min 4 GB VRAM · Rec 8 GB VRAM · Min 8 GB RAM · ~6 GB Disk.
- **Auto-Tuned Tier Flags:** `cpu` → `--flag_force_cpu`, GPU tiers → CUDA accelerated.
- **Models:** `liveportrait-weights` (`1.8 GB`, `KlingTeam/LivePortrait`).
- **Launch Modes:** `webui` (default port `8890`) + `terminal` (`inference.py`).

---

## 9. `upscale-cutout` — Real-ESRGAN & BiRefNet
- **Category:** ✨ Vision & Upscale · **Upstream:** [`chaiNNer-org/spandrel`](https://github.com/chaiNNer-org/spandrel) + [`danielgatis/rembg`](https://github.com/danielgatis/rembg) · **License:** MIT
- **Install Strategy:** `python_pkg` — Isolated `uv` Python `3.11` + hardware-matched PyTorch & ONNX Runtime + `spandrel` (eliminates legacy `basicsr` / `torchvision` breakage!) + `rembg` + `gradio` + bundled `upscale_cutout_runner.py`.
- **Requirements:** Min 0 GB VRAM (CPU-fast) · Rec 4 GB VRAM · Min 4 GB RAM · ~2 GB Disk.
- **Auto-Tuned Tier Flags:** `cpu` → `--device cpu`, `low` → `--device cuda --tile 256`, `medium`/`high` → `--device cuda --tile 512`, `ultra` → `--device cuda --tile 0`.
- **Models:** `realesrgan-x4` (`67 MB`), `realesrgan-x2` (`67 MB`); BiRefNet/ISNet/U2Net ONNX weights auto-cached by `rembg`.
- **Launch Modes:**
  - `terminal` (default): Native Terminal Vision Studio with **24-bit TrueColor inline half-block image preview**.
  - `webui`: Local Gradio studio (default port `7863`).

---

## 10. `triposr` — TripoSR 3D
- **Category:** 🧊 3D Generation · **Upstream:** [`VAST-AI-Research/TripoSR`](https://github.com/VAST-AI-Research/TripoSR) · **License:** MIT
- **Install Strategy:** `python_git` — Isolated `uv` Python `3.11` + hardware-matched PyTorch & ONNX Runtime + filtered `requirements.txt` + **automatic zero-compile patch**: strips `git+https://github.com/tatsy/torchmcubes.git`, installs prebuilt `PyMCubes`, and generates a `torchmcubes.py` drop-in shim inside the repo root.
- **Requirements:** Min 6 GB VRAM · Rec 8 GB VRAM · Min 8 GB RAM · ~4 GB Disk (CPU fallback supported).
- **Auto-Tuned Tier Flags:** `cpu` → `--device cpu`, GPU tiers → `--device cuda:0`.
- **Launch Modes:** `webui` (default port `7864`) + `terminal` (`run.py`, exports `.glb` or `.obj`).
