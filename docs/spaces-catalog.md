# ✦ Curated Local AI Spaces Catalog (55 Integrations)

LocalSpace ships **55 ready-to-run open-source AI & ML Spaces** organized across **9 categories**, all curated for consumer hardware (CPU laptops & 4–24 GB NVIDIA GPUs) with zero Docker, Node.js, or administrator requirements. In **v0.3.0**, **54 of 55 Spaces** launch a full standalone desktop Studio WebUI (**`webui`**) with drag-and-drop uploaders, full creator controls, and live runtime logs (while preserving `terminal` CLI mode as a secondary option).

> Browse interactively in the 3-pane TUI (`localspace`) or by category in the CLI (`localspace list --grouped`). Every Space supports full [Per-Space Settings & Launch Profiles](settings.md) and 1-click YAML forking (`localspace recipes fork <id>`).

## Category Summary

| Category | Spaces | Highlights |
|---|---:|---|
| 💬 **[💬](#llm)** (`llm`) | 6 | Aider AI Coder, HF Transformers Studio, KoboldCpp, llama.cpp Studio |
| 🎨 **[🎨](#image)** (`image`) | 7 | ComfyUI, Diffusers Turbo Studio, Fooocus SDXL, Illusion Diffusion & QR Art |
| 👁 **[👁](#vision)** (`vision`) | 8 | CLIP Interrogator, Depth Anything V2, Face Restore Studio (GFPGAN), Florence-2 Vision Studio |
| 🎬 **[🎬](#video)** (`video`) | 6 | FramePack Video Studio, LivePortrait, LTX-Video Studio, MatAnyone Video Matting |
| 🎙 **[🎙](#speech)** (`speech`) | 7 | Chatterbox Expressive TTS, Dia 1.6B Dialogue TTS, F5-TTS Voice Cloning, Faster-Whisper |
| 🎵 **[🎵](#audio)** (`audio`) | 6 | ACE-Step 1.5 Music, Bark Generative Audio, DeepFilterNet3 Denoiser, Demucs Stem Separator |
| 🧊 **[🧊](#3d)** (`3d`) | 5 | DUSt3R 3D Reconstruction, Hunyuan3D-2 Studio, Microsoft TRELLIS 3D, Stable Fast 3D (SF3D) |
| 📄 **[📄](#ocr)** (`ocr`) | 5 | IBM Docling, Marker PDF to Markdown, Microsoft MarkItDown, PaddleOCR Studio |
| 🤖 **[🤖](#agents)** (`agents`) | 5 | Browser-Use AI Agent, HuggingFace SmolAgents, Kotaemon Document RAG, Local Deep Research |

---

<a id="llm"></a>
## 💬 💬 (6)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 🛠 **[Aider AI Coder](https://aider.chat)** | `aider-chat` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Terminal AI pair programmer that edits codebases & commits cleanly using local LLMs |
| 🤗 **[HF Transformers Studio](https://huggingface.co/docs/transformers)** | `transformers-chat` | `python_pkg` (Py 3.11) | 0 GB / 6 GB | ⚡ Fast | **`webui`**, `terminal` | Run any HuggingFace causal LLM (Qwen2.5, SmolLM2, Gemma, Llama) directly via PyTorch |
| 🐉 **[KoboldCpp](https://github.com/LostRuins/koboldcpp)** | `koboldcpp` | Prebuilt Binary | 0 GB / 6 GB | ⚡ Fast | **`webui`** | Zero-dependency single-binary GGUF engine with KoboldAI Lite & OpenAI API |
| 🦙 **[llama.cpp Studio](https://github.com/ggml-org/llama.cpp)** | `llama-cpp` | Prebuilt Binary | 0 GB / 6 GB | ⚡ Fast | **`terminal_chat`**, `webui` | Blazing-fast local LLMs with native terminal chat & built-in WebUI |
| 🌐 **[Open WebUI](https://openwebui.com)** | `open-webui` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`** | Modern ChatGPT-style self-hosted AI dashboard for local OpenAI & llama.cpp backends |
| 📚 **[Text Generation WebUI](https://github.com/oobabooga/textgen)** | `text-generation-webui` | `python_git` (Py 3.11) | 0 GB / 8 GB | ✓ Supported | **`webui`** | Oobabooga's Swiss-army-knife local LLM interface (chat, instruct, notebook, LoRA) |

<a id="image"></a>
## 🎨 🎨 (7)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 🧩 **[ComfyUI](https://www.comfy.org/)** | `comfyui` | `python_git` (Py 3.12) | 4 GB / 8 GB | ✓ Supported | **`webui`** | Node-based generative studio for Flux, SDXL, Wan2.1 & LTX-Video |
| ⚡ **[Diffusers Turbo Studio](https://huggingface.co/docs/diffusers)** | `diffusers-studio` | `python_pkg` (Py 3.11) | 0 GB / 6 GB | ✓ Supported | **`webui`**, `terminal` | 1-to-4 step instant image generation (SD-Turbo & SDXL-Turbo) with terminal preview |
| 🎨 **[Fooocus SDXL](https://github.com/lllyasviel/Fooocus)** | `fooocus` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | **`webui`** | Zero-tweaking, Midjourney-quality local image generation |
| 🌀 **[Illusion Diffusion & QR Art](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster)** | `illusion-diffusion` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | **`webui`**, `terminal` | Iconic HuggingFace Space: hidden optical illusions & artistic scannable QR codes |
| 🖌 **[InvokeAI Studio](https://invoke.ai)** | `invokeai` | `python_pkg` (Py 3.11) | 6 GB / 12 GB | ✓ Supported | **`webui`** | Pro-grade Unified Canvas, layer-based inpainting, outpainting & node workflows |
| 🔥 **[SD WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge)** | `sd-webui-forge` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | **`webui`** | Memory-turbocharged Stable Diffusion & FLUX WebUI (A1111 successor for 4–12GB GPUs) |
| 🌌 **[SD.Next](https://github.com/vladmandic/sdnext)** | `sdnext` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | **`webui`** | Next-gen Diffusers, FLUX, SD 3.5, Lumina & OmniGen studio with rich presets |

<a id="vision"></a>
## 👁 👁 (8)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 🔍 **[CLIP Interrogator](https://github.com/pharmapsychotic/clip-interrogator)** | `clip-interrogator` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | **`webui`**, `terminal` | Reverse-engineer any image into detailed Stable Diffusion & FLUX prompts |
| 🗻 **[Depth Anything V2](https://depth-anything-v2.github.io)** | `depth-anything-v2` | `python_git` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | State-of-the-art monocular depth maps for ControlNet, 3D parallax & VFX |
| 🪄 **[Face Restore Studio (GFPGAN)](https://github.com/TencentARC/GFPGAN)** | `codeformer-restore` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | Restore blurry, vintage, or AI-distorted portraits with GFPGAN, CodeFormer & RestoreFormer |
| 👁 **[Florence-2 Vision Studio](https://huggingface.co/microsoft/Florence-2-base)** | `florence2-vision` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | Microsoft's tiny 0.23B vision powerhouse: rich captioning, object detection & OCR |
| 🧹 **[IOPaint (LaMa & Inpaint)](https://github.com/Sanster/IOPaint)** | `iopaint` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`** | Local AI magic eraser, object removal, outpainting & PowerPaint WebUI |
| ✨ **[Real-ESRGAN & BiRefNet](https://github.com/chaiNNer-org/spandrel)** | `upscale-cutout` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | 4x AI image super-resolution & studio-grade background removal |
| ✂ **[Segment Anything 2 (SAM 2)](https://ai.meta.com/sam2)** | `sam2-studio` | `python_git` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | **`webui`**, `terminal` | Meta's universal promptable image & object segmentation studio |
| 🎯 **[Ultralytics YOLO11 Vision](https://docs.ultralytics.com)** | `yolo-vision` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | **`webui`**, `terminal` | Real-time object detection, instance segmentation & human pose estimation |

<a id="video"></a>
## 🎬 🎬 (6)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 🎞 **[FramePack Video Studio](https://lllyasviel.github.io/frame_pack_gitpage)** | `framepack` | `python_git` (Py 3.10) | 6 GB / 8 GB | GPU Only | **`webui`**, `webui_f1` | Animate single images into 60-second videos on just 6GB VRAM (by lllyasviel) |
| 🎬 **[LivePortrait](https://liveportrait.github.io/)** | `liveportrait` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | **`webui`**, `terminal` | Bring any portrait photo to life with expressive facial animation |
| ⚡ **[LTX-Video Studio](https://github.com/Lightricks/LTX-Video)** | `ltx-video` | `python_git` (Py 3.11) | 8 GB / 12 GB | GPU Only | **`webui`**, `terminal` | Lightricks' fast DiT text-to-video & image-to-video generator |
| 🎭 **[MatAnyone Video Matting](https://pq-yang.github.io/projects/MatAnyone)** | `matanyone` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | **`webui`** | Precision AI video background removal & alpha-matte extraction with strand-level hair detail |
| ⏩ **[RIFE Frame Interpolation](https://github.com/hzwer/ECCV2022-RIFE)** | `rife-interpolate` | `python_git` (Py 3.11) | 2 GB / 4 GB | ✓ Supported | **`webui`**, `terminal` | Real-time AI optical-flow frame-rate upscaling (24/30fps -> 60/120fps slow-mo) |
| 🎥 **[Wan2.1 GP (Low-VRAM Video)](https://github.com/deepbeepmeep/WanGP)** | `wangp` | `python_git` (Py 3.10) | 6 GB / 12 GB | GPU Only | **`webui`** | Generate Wan 2.1, HunyuanVideo & LTX-Video clips on 6–12GB consumer GPUs |

<a id="speech"></a>
## 🎙 🎙 (7)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 💬 **[Chatterbox Expressive TTS](https://github.com/resemble-ai/chatterbox)** | `chatterbox-tts` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | **`webui`**, `terminal` | Resemble AI's open-source emotion-controlled speech & zero-shot voice cloning |
| 🎙 **[Dia 1.6B Dialogue TTS](https://github.com/nari-labs/dia)** | `dia-dialogue` | `python_git` (Py 3.11) | 6 GB / 10 GB | GPU Only | **`webui`** | Ultra-realistic multi-speaker podcast dialogue with [S1]/[S2] tags & natural laughter |
| 🗣 **[F5-TTS Voice Cloning](https://github.com/SWivid/F5-TTS)** | `f5-tts` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | **`webui`** | Zero-shot natural voice cloning & speech synthesis from a 5-second reference clip |
| 🎙 **[Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)** | `faster-whisper` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | 4x faster local speech-to-text transcription (SRT, VTT, TXT) |
| 🗣 **[Kokoro-82M TTS](https://github.com/hexgrad/kokoro)** | `kokoro-tts` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Studio-quality neural text-to-speech faster than real-time even on CPU |
| 🪶 **[Piper Neural TTS](https://github.com/OHF-Voice/piper1-gpl)** | `piper-tts` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Blazing-fast 100% offline ONNX neural TTS across 30+ languages (CPU rocket!) |
| ⏱ **[WhisperX Word-Aligned STT](https://github.com/m-bain/whisperX)** | `whisperx` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | Batched Whisper transcription with wav2vec2 word-level timestamps & diarization |

<a id="audio"></a>
## 🎵 🎵 (6)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 🎵 **[ACE-Step 1.5 Music](https://github.com/ACE-Step/ACE-Step-1.5)** | `ace-step` | `python_git` (Py 3.11) | 4 GB / 12 GB | ✓ Supported | **`webui`** | Open-source local song & music generation with lyrics, vocals & styles |
| 🔊 **[Bark Generative Audio](https://github.com/suno-ai/bark)** | `bark-audio` | `python_pkg` (Py 3.11) | 0 GB / 6 GB | ✓ Supported | **`webui`**, `terminal` | Suno's transformer audio generator for expressive speech, singing, laughter & SFX |
| 🔇 **[DeepFilterNet3 Denoiser](https://github.com/Rikorose/DeepFilterNet)** | `deepfilternet` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Real-time 48kHz AI speech & podcast noise removal (runs blazing fast on CPU!) |
| 🎚 **[Demucs Stem Separator](https://github.com/adefossez/demucs)** | `demucs` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | Split any song into vocals, drums, bass, guitar, piano & other stems |
| 🎹 **[MusicGen Studio](https://huggingface.co/facebook/musicgen-small)** | `musicgen-studio` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | **`webui`**, `terminal` | Meta AI's text-to-music composer running cleanly in terminal (300M–1.5B) |
| 🎛 **[UVR Audio Separator](https://github.com/nomadkaraoke/python-audio-separator)** | `audio-separator` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | **`webui`**, `terminal` | Ultimate Vocal Remover (MDX-Net / RoFormer / VR) studio-quality stem isolation |

<a id="3d"></a>
## 🧊 🧊 (5)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 📐 **[DUSt3R 3D Reconstruction](https://dust3r.europe.naverlabs.com)** | `dust3r` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | **`webui`** | Turn 2+ ordinary photos into dense 3D point clouds, meshes & camera poses |
| 🗿 **[Hunyuan3D-2 Studio](https://3d.hunyuan.tencent.com)** | `hunyuan3d-2` | `python_git` (Py 3.11) | 6 GB / 12 GB | GPU Only | **`webui`** | Tencent's flagship high-resolution textured 3D asset generator from a single image |
| 💠 **[Microsoft TRELLIS 3D](https://trellis3d.github.io)** | `trellis-3d` | `python_git` (Py 3.11) | 12 GB / 16 GB | GPU Only | **`webui`** | Structured 3D latents turning single images into GLB meshes & 3D Gaussian Splats |
| 🚀 **[Stable Fast 3D (SF3D)](https://stablefast3d.github.io)** | `stable-fast-3d` | `python_git` (Py 3.11) | 6 GB / 8 GB | GPU Only | **`webui`**, `terminal` | Stability AI's sub-second single-image to UV-unwrapped PBR 3D mesh generator |
| 🧊 **[TripoSR 3D](https://github.com/VAST-AI-Research/TripoSR)** | `triposr` | `python_git` (Py 3.11) | 6 GB / 8 GB | ✓ Supported | **`webui`**, `terminal` | Generate a textured 3D mesh (.glb / .obj) from a single photo in seconds |

<a id="ocr"></a>
## 📄 📄 (5)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 📑 **[IBM Docling](https://docling-project.github.io/docling)** | `docling` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | **`webui`**, `terminal` | Parse complex PDFs, DOCX, PPTX & scans into clean LLM-ready Markdown & JSON |
| 📝 **[Marker PDF to Markdown](https://github.com/datalab-to/marker)** | `marker-pdf` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | **`webui`**, `terminal` | High-accuracy scientific PDF, LaTeX equation & table converter to clean Markdown |
| ⚡ **[Microsoft MarkItDown](https://github.com/microsoft/markitdown)** | `markitdown` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Instant zero-GPU conversion of PDF, Word, Excel, PowerPoint, HTML & ZIP to Markdown |
| 📄 **[PaddleOCR Studio](https://github.com/PaddlePaddle/PaddleOCR)** | `paddleocr-studio` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Ultra-lightweight multilingual OCR & document text extractor (CPU rocket!) |
| ☀ **[Surya Multilingual OCR](https://github.com/datalab-to/surya)** | `surya-ocr` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | **`webui`**, `terminal` | 90+ language neural OCR, layout analysis, reading order & table recognition |

<a id="agents"></a>
## 🤖 🤖 (5)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Launch Modes | Description |
|---|---|---|---|---|---|---|
| 🧭 **[Browser-Use AI Agent](https://browser-use.com)** | `browser-use` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Autonomous Playwright browser automation driven by your local or OpenAI LLM |
| 🤖 **[HuggingFace SmolAgents](https://huggingface.co/docs/smolagents)** | `smolagents-studio` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Lightweight code-writing local AI agent powered by your own llama.cpp / OpenAI server |
| 🗂 **[Kotaemon Document RAG](https://cinnamon.github.io/kotaemon)** | `kotaemon-rag` | `python_git` (Py 3.10) | 0 GB / 0 GB | ⚡ Fast | **`webui`** | Clean Gradio RAG workspace to chat with PDFs, citations & local vector search |
| 🔬 **[Local Deep Research](https://github.com/LearningCircuit/local-deep-research)** | `local-deep-research` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`** | Iterative multi-source AI research assistant that produces cited deep-dive reports |
| 💻 **[Open Interpreter](https://openinterpreter.com)** | `open-interpreter` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | **`webui`**, `terminal` | Natural-language local Python & data-analysis execution agent right in your terminal |
