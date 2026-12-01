# ✦ Curated Local AI Spaces Catalog (105 Integrations)

LocalSpace ships **105 ready-to-run open-source AI & ML Spaces** organized across **9 categories**, all curated for consumer hardware (CPU laptops & 4–24 GB NVIDIA GPUs, with explicit 8 GB VRAM + 32 GB RAM optimizations) with zero Docker, Node.js, or administrator requirements. In **v0.6.0**, **104 of 105 Spaces** launch a full standalone desktop Studio WebUI (**`webui`**) with drag-and-drop uploaders, full creator controls, 100% unique default ports, and live runtime logs (while preserving `terminal` CLI mode where applicable).

> Browse interactively in the 3-pane TUI (`localspace`) or by category in the CLI (`localspace list --grouped`). Every Space supports full [Per-Space Settings & Launch Profiles](settings.md) and 1-click YAML forking (`localspace recipes fork <id>`).

## Category Summary

| Category | Spaces | Highlights |
|---|---:|---|
| 💬 **[LLMs & Chat](#llm)** (`llm`) | 6 | Aider AI Coder, HF Transformers Studio, KoboldCpp, llama.cpp Studio, Open WebUI |
| 🎨 **[Image Gen](#image)** (`image`) | 15 | ComfyUI, ControlNet Multi-Mode Studio, Diffusers Turbo Studio, FLUX.1 Schnell 8GB Studio, Fooocus SDXL |
| 👁 **[Vision & Edit](#vision)** (`vision`) | 15 | Apple Depth Pro Metric Depth, CLIP Interrogator, DDColor Photo Colorizer, Depth Anything V2, Face Restore Studio (GFPGAN) |
| 🎬 **[Video & Motion](#video)** (`video`) | 14 | AnimateDiff-Lightning Studio, EchoMimic Audio Portrait, FramePack Video Studio, LivePortrait, LTX-Video Studio |
| 🎙 **[Speech & Voice](#speech)** (`speech`) | 14 | Applio RVC Voice Conversion, Chatterbox Expressive TTS, Dia 1.6B Dialogue TTS, F5-TTS Voice Cloning, Faster-Whisper |
| 🎵 **[Audio & Music](#audio)** (`audio`) | 14 | ACE-Step 1.5 Music, AudioLDM 2 Text-to-SFX & Music, AudioSR 48kHz Super-Resolution, Bark Generative Audio, DeepFilterNet3 Denoiser |
| 🧊 **[3D Generation](#3d)** (`3d`) | 12 | 3D Asset Inspector & Remesher, DSINE Surface Normals Studio, DUSt3R 3D Reconstruction, Hunyuan3D-2 Studio, Microsoft TRELLIS 3D |
| 📄 **[Docs & OCR](#ocr)** (`ocr`) | 10 | EasyOCR 80+ Language Studio, IBM Docling, IBM SmolDocling-256M OCR, Marker PDF to Markdown, Microsoft MarkItDown |
| 🤖 **[Agents & RAG](#agents)** (`agents`) | 5 | Browser-Use AI Agent, HuggingFace SmolAgents, Kotaemon Document RAG, Local Deep Research, Open Interpreter |

---

<a id="llm"></a>
## 💬 LLMs & Chat (6)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🛠 **[Aider AI Coder](https://aider.chat)** | `aider-chat` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7891` | **`webui`**, `terminal` | Terminal AI pair programmer that edits codebases & commits cleanly using local LLMs |
| 🤗 **[HF Transformers Studio](https://huggingface.co/docs/transformers)** | `transformers-chat` | `python_pkg` (Py 3.11) | 0 GB / 6 GB | ⚡ Fast | `7894` | **`webui`**, `terminal` | Run any HuggingFace causal LLM (Qwen2.5, SmolLM2, Gemma, Llama) directly via PyTorch |
| 🐉 **[KoboldCpp](https://github.com/LostRuins/koboldcpp)** | `koboldcpp` | Prebuilt Binary | 0 GB / 6 GB | ⚡ Fast | `5001` | **`webui`** | Zero-dependency single-binary GGUF engine with KoboldAI Lite & OpenAI API |
| 🦙 **[llama.cpp Studio](https://github.com/ggml-org/llama.cpp)** | `llama-cpp` | Prebuilt Binary | 0 GB / 6 GB | ⚡ Fast | `8080` | **`terminal_chat`**, `webui` | Blazing-fast local LLMs with native terminal chat & built-in WebUI |
| 🌐 **[Open WebUI](https://openwebui.com)** | `open-webui` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `3000` | **`webui`** | Modern ChatGPT-style self-hosted AI dashboard for local OpenAI & llama.cpp backends |
| 📚 **[Text Generation WebUI](https://github.com/oobabooga/textgen)** | `text-generation-webui` | `python_git` (Py 3.11) | 0 GB / 8 GB | ✓ Supported | `7860` | **`webui`** | Oobabooga's Swiss-army-knife local LLM interface (chat, instruct, notebook, LoRA) |

<a id="image"></a>
## 🎨 Image Gen (15)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🧩 **[ComfyUI](https://www.comfy.org/)** | `comfyui` | `python_git` (Py 3.12) | 4 GB / 8 GB | ✓ Supported | `8188` | **`webui`** | Node-based generative studio for Flux, SDXL, Wan2.1 & LTX-Video |
| ◈ **[ControlNet Multi-Mode Studio](https://github.com/lllyasviel/ControlNet)** | `controlnet-studio` | `python_pkg` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7911` | **`webui`** | Structure-locked generation via Canny, Depth, Scribble, Lineart, SoftEdge & OpenPose |
| ⚡ **[Diffusers Turbo Studio](https://huggingface.co/docs/diffusers)** | `diffusers-studio` | `python_pkg` (Py 3.11) | 0 GB / 6 GB | ✓ Supported | `7867` | **`webui`**, `terminal` | 1-to-4 step instant image generation (SD-Turbo & SDXL-Turbo) with terminal preview |
| ⚡ **[FLUX.1 Schnell 8GB Studio](https://blackforestlabs.ai)** | `flux-schnell-studio` | `python_pkg` (Py 3.11) | 6 GB / 8 GB | ✓ Supported | `7913` | **`webui`** | 4-step photorealistic FLUX & FLUX.1-Lite studio tuned for 8 GB VRAM + 32 GB RAM |
| 🎨 **[Fooocus SDXL](https://github.com/lllyasviel/Fooocus)** | `fooocus` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | `7865` | **`webui`** | Zero-tweaking, Midjourney-quality local image generation |
| ☀ **[IC-Light AI Relighting](https://github.com/lllyasviel/IC-Light)** | `ic-light-relight` | `python_git` (Py 3.10) | 6 GB / 8 GB | GPU Only | `7912` | **`webui`**, `webui_bg` | Studio-grade foreground & background AI relighting with directional light presets (lllyasviel) |
| 🌀 **[Illusion Diffusion & QR Art](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster)** | `illusion-diffusion` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7868` | **`webui`**, `terminal` | Iconic HuggingFace Space: hidden optical illusions & artistic scannable QR codes |
| ✎ **[InstructPix2Pix Studio](https://www.timothybrooks.com/instruct-pix2pix)** | `instruct-pix2pix` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7910` | **`webui`** | Edit any photograph using plain English instructions (InstructPix2Pix & MagicBrush) |
| 🖌 **[InvokeAI Studio](https://invoke.ai)** | `invokeai` | `python_pkg` (Py 3.11) | 6 GB / 12 GB | ✓ Supported | `9090` | **`webui`** | Pro-grade Unified Canvas, layer-based inpainting, outpainting & node workflows |
| 🎨 **[Neural Style & DeepDream (VoC)](https://softology.pro/voc.htm)** | `neural-style-studio` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7915` | **`webui`** | Classic Visions of Chaos VGG19 Gatys style transfer & multi-octave DeepDream studio |
| ◈ **[PBR & Seamless Texture Studio](https://github.com/huggingface/diffusers)** | `pbr-texture-studio` | `python_pkg` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7916` | **`webui`** | Generate seamless tileable 3D textures + extract Albedo, Normal, Roughness & Metallic maps |
| 🔥 **[SD WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge)** | `sd-webui-forge` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | `7895` | **`webui`** | Memory-turbocharged Stable Diffusion & FLUX WebUI (A1111 successor for 4–12GB GPUs) |
| 🌌 **[SD.Next](https://github.com/vladmandic/sdnext)** | `sdnext` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7897` | **`webui`** | Next-gen Diffusers, FLUX, SD 3.5, Lumina & OmniGen studio with rich presets |
| ⚡ **[SDXL-Lightning Studio](https://huggingface.co/ByteDance/SDXL-Lightning)** | `sdxl-lightning-studio` | `python_pkg` (Py 3.11) | 6 GB / 8 GB | ✓ Supported | `7914` | **`webui`** | ByteDance 2/4/8-step full 1024px SDXL Txt2Img & Img2Img studio (8 GB VRAM ready) |
| ❖ **[VTracer SVG Vectorizer](https://www.visioncortex.org/vtracer/)** | `svg-vector-studio` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7917` | **`webui`**, `terminal` | Blazing-fast Rust raster-to-SVG vectorizer for logos, artwork, pixel art & photos (CPU) |

<a id="vision"></a>
## 👁 Vision & Edit (15)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🗻 **[Apple Depth Pro Metric Depth](https://github.com/apple/ml-depth-pro)** | `depth-pro-studio` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7920` | **`webui`** | Sub-second absolute metric depth in real meters, lens focal length & 3D .PLY point cloud |
| 🔍 **[CLIP Interrogator](https://github.com/pharmapsychotic/clip-interrogator)** | `clip-interrogator` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7873` | **`webui`**, `terminal` | Reverse-engineer any image into detailed Stable Diffusion & FLUX prompts |
| 🎨 **[DDColor Photo Colorizer](https://piddnad.github.io/DDColor-page/)** | `ddcolor-colorize` | `python_git` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7918` | **`webui`** | Photorealistic B&W photo restoration & colorization (VoC classic) with Before/After slider |
| 🗻 **[Depth Anything V2](https://depth-anything-v2.github.io)** | `depth-anything-v2` | `python_git` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7869` | **`webui`**, `terminal` | State-of-the-art monocular depth maps for ControlNet, 3D parallax & VFX |
| 🪄 **[Face Restore Studio (GFPGAN)](https://github.com/TencentARC/GFPGAN)** | `codeformer-restore` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7870` | **`webui`**, `terminal` | Restore blurry, vintage, or AI-distorted portraits with GFPGAN, CodeFormer & RestoreFormer |
| 👁 **[Florence-2 Vision Studio](https://huggingface.co/microsoft/Florence-2-base)** | `florence2-vision` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7872` | **`webui`**, `terminal` | Microsoft's tiny 0.23B vision powerhouse: rich captioning, object detection & OCR |
| 🎯 **[Grounding DINO Open-Vocab](https://github.com/IDEA-Research/GroundingDINO)** | `grounding-dino-studio` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7921` | **`webui`** | Zero-shot text-prompted object detection — type any objects, export crops & JSON |
| 🧹 **[IOPaint (LaMa & Inpaint)](https://github.com/Sanster/IOPaint)** | `iopaint` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `8081` | **`webui`** | Local AI magic eraser, object removal, outpainting & PowerPaint WebUI |
| ◈ **[Marigold Dense Vision Suite](https://marigoldmonodepth.github.io/)** | `marigold-vision` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7919` | **`webui`** | CVPR Best Paper diffusion Depth v1.1, Surface Normals v1.1 & Intrinsic PBR decomposition |
| 🌙 **[Moondream2 Vision AI](https://moondream.ai/)** | `moondream-vision` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7922` | **`webui`** | Fast 1.9B local VLM for captioning, Visual Q&A + reasoning, detection & point localization |
| ✨ **[Real-ESRGAN & BiRefNet](https://github.com/chaiNNer-org/spandrel)** | `upscale-cutout` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7863` | **`webui`**, `terminal` | 4x AI image super-resolution & studio-grade background removal |
| ✨ **[SCUNet & SwinIR Photo Restoration](https://github.com/cszn/SCUNet)** | `photo-denoise-deblur` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7924` | **`webui`** | Blind denoising & JPEG artifact removal (VoC classic) with 8 official KAIR/SwinIR models |
| ✂ **[Segment Anything 2 (SAM 2)](https://ai.meta.com/sam2)** | `sam2-studio` | `python_git` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7871` | **`webui`**, `terminal` | Meta's universal promptable image & object segmentation studio |
| 👁 **[SmolVLM2 Image & Video AI](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)** | `smolvlm2-video` | `python_pkg` (Py 3.11) | 0 GB / 6 GB | ✓ Supported | `7923` | **`webui`** | HuggingFace's compact multimodal Image & Video analyzer (256M–2.2B) in < 6 GB VRAM |
| 🎯 **[Ultralytics YOLO11 Vision](https://docs.ultralytics.com)** | `yolo-vision` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | `7874` | **`webui`**, `terminal` | Real-time object detection, instance segmentation & human pose estimation |

<a id="video"></a>
## 🎬 Video & Motion (14)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🎬 **[AnimateDiff-Lightning Studio](https://huggingface.co/ByteDance/AnimateDiff-Lightning)** | `animatediff-studio` | `python_pkg` (Py 3.11) | 6 GB / 8 GB | GPU Only | `7952` | **`webui`** | 4-step text-to-video + 6 cinematic Camera MotionLoRAs (Zoom, Pan, Tilt) for 8 GB GPUs |
| 🎭 **[EchoMimic Audio Portrait](https://badtobest.github.io/echomimic.html)** | `echomimic-avatar` | `python_git` (Py 3.10) | 6 GB / 8 GB | GPU Only | `7947` | **`webui`** | Lifelike audio-driven diffusion portrait animation with editable facial landmarks |
| 🎞 **[FramePack Video Studio](https://lllyasviel.github.io/frame_pack_gitpage)** | `framepack` | `python_git` (Py 3.10) | 6 GB / 8 GB | GPU Only | `7899` | **`webui`**, `webui_f1` | Animate single images into 60-second videos on just 6GB VRAM (by lllyasviel) |
| 🎬 **[LivePortrait](https://liveportrait.github.io/)** | `liveportrait` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | `8890` | **`webui`**, `terminal` | Bring any portrait photo to life with expressive facial animation |
| ⚡ **[LTX-Video Studio](https://github.com/Lightricks/LTX-Video)** | `ltx-video` | `python_git` (Py 3.11) | 8 GB / 12 GB | GPU Only | `7892` | **`webui`**, `terminal` | Lightricks' fast DiT text-to-video & image-to-video generator |
| 🎭 **[MatAnyone Video Matting](https://pq-yang.github.io/projects/MatAnyone)** | `matanyone` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7900` | **`webui`** | Precision AI video background removal & alpha-matte extraction with strand-level hair detail |
| 🎯 **[Meta CoTracker3 Motion Tracker](https://cotracker3.github.io/)** | `cotracker3-motion` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7949` | **`webui`** | Track dense point grids across occlusions in any video + CSV trajectory & trail MP4 export |
| 👄 **[MuseTalk Real-Time Lip-Sync](https://github.com/TMElyralab/MuseTalk)** | `musetalk-lipsync` | `python_git` (Py 3.10) | 6 GB / 8 GB | GPU Only | `7946` | **`webui`** | Re-sync any talking video to dubbed or translated audio in real time (~8 GB VRAM) |
| 🌊 **[RAFT Optical Flow VFX (VoC)](https://pytorch.org/vision/main/models/raft.html)** | `raft-optical-flow` | `python_pkg` (Py 3.11) | 2 GB / 6 GB | ✓ Supported | `7950` | **`webui`** | Classic Visions of Chaos dense optical flow color-wheel, heatmaps & motion vectors |
| ✨ **[Real-ESRGAN Video Upscaler (VoC)](https://github.com/xinntao/Real-ESRGAN)** | `video-upscale-studio` | `python_pkg` (Py 3.11) | 2 GB / 6 GB | ✓ Supported | `7951` | **`webui`** | Frame-by-frame 2x/4x AI video super-resolution with tiling & lossless audio passthrough |
| ⏩ **[RIFE Frame Interpolation](https://github.com/hzwer/ECCV2022-RIFE)** | `rife-interpolate` | `python_git` (Py 3.11) | 2 GB / 4 GB | ✓ Supported | `7893` | **`webui`**, `terminal` | Real-time AI optical-flow frame-rate upscaling (24/30fps -> 60/120fps slow-mo) |
| 🗣 **[SadTalker Talking Photo](https://sadtalker.github.io/)** | `sadtalker-studio` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | `7945` | **`webui`** | Single portrait photo + audio -> expressive 3D-motion talking head (still mode & pose style) |
| 🗻 **[Video Depth Anything Studio](https://videodepthanything.github.io/)** | `video-depth-anything` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7948` | **`webui`** | Temporally consistent, flicker-free depth videos for Blender, Nuke & After Effects VFX |
| 🎥 **[Wan2.1 GP (Low-VRAM Video)](https://github.com/deepbeepmeep/WanGP)** | `wangp` | `python_git` (Py 3.10) | 6 GB / 12 GB | GPU Only | `7898` | **`webui`** | Generate Wan 2.1, HunyuanVideo & LTX-Video clips on 6–12GB consumer GPUs |

<a id="speech"></a>
## 🎙 Speech & Voice (14)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🎙 **[Applio RVC Voice Conversion](https://applio.org/)** | `applio-rvc` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7930` | **`webui`** | Official flagship RVC WebUI for voice conversion, RMVPE/FCPE pitch extraction & training |
| 💬 **[Chatterbox Expressive TTS](https://github.com/resemble-ai/chatterbox)** | `chatterbox-tts` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7877` | **`webui`**, `terminal` | Resemble AI's open-source emotion-controlled speech & zero-shot voice cloning |
| 🎙 **[Dia 1.6B Dialogue TTS](https://github.com/nari-labs/dia)** | `dia-dialogue` | `python_git` (Py 3.11) | 6 GB / 10 GB | GPU Only | `7875` | **`webui`** | Ultra-realistic multi-speaker podcast dialogue with [S1]/[S2] tags & natural laughter |
| 🗣 **[F5-TTS Voice Cloning](https://github.com/SWivid/F5-TTS)** | `f5-tts` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7901` | **`webui`** | Zero-shot natural voice cloning & speech synthesis from a 5-second reference clip |
| 🎙 **[Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)** | `faster-whisper` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7861` | **`webui`**, `terminal` | 4x faster local speech-to-text transcription (SRT, VTT, TXT) |
| 🐟 **[Fish Speech 1.5 Voice Studio](https://speech.fish.audio/)** | `fish-speech-studio` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7932` | **`webui`** | Top-ranked open-source multilingual zero-shot voice cloning & ultra-natural TTS (v1.5) |
| 🗣 **[Fun-CosyVoice 2 Multilingual TTS](https://funaudiollm.github.io/cosyvoice2/)** | `cosyvoice-studio` | `python_git` (Py 3.10) | 4 GB / 6 GB | ✓ Supported | `7933` | **`webui`** | Alibaba's zero-shot voice cloning, cross-lingual synthesis & instruction-controlled emotion TTS |
| 🗣 **[Kokoro-82M TTS](https://github.com/hexgrad/kokoro)** | `kokoro-tts` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7862` | **`webui`**, `terminal` | Studio-quality neural text-to-speech faster than real-time even on CPU |
| 💬 **[Orpheus 3B Expressive TTS](https://github.com/canopyai/Orpheus-TTS)** | `orpheus-tts-studio` | `python_pkg` (Py 3.11) | 6 GB / 8 GB | ✓ Supported | `7935` | **`webui`** | Human-like speech with natural <laugh>, <chuckle>, <sigh> & <gasp> emotion tags (ungated) |
| 🎭 **[Parler-TTS Voice Designer](https://github.com/huggingface/parler-tts)** | `parler-tts-studio` | `python_pkg` (Py 3.10) | 0 GB / 4 GB | ✓ Supported | `7934` | **`webui`** | Describe any voice in natural English (pitch, pace, emotion, acoustics) + speech prompt |
| 🪶 **[Piper Neural TTS](https://github.com/OHF-Voice/piper1-gpl)** | `piper-tts` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7878` | **`webui`**, `terminal` | Blazing-fast 100% offline ONNX neural TTS across 30+ languages (CPU rocket!) |
| 🎤 **[Seed-VC Zero-Shot Voice & Singing](https://github.com/Plachtaa/seed-vc)** | `seed-vc-studio` | `python_git` (Py 3.10) | 4 GB / 8 GB | ✓ Supported | `7931` | **`webui`** | Convert speech OR singing voice from a 1–10s reference clip — zero training required |
| ✂ **[Silero VAD & Smart Audio Cutter](https://github.com/snakers4/silero-vad)** | `silero-vad-studio` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7936` | **`webui`** | Real-time silence removal, speech timestamp splitting & SRT/Audacity label export (CPU) |
| ⏱ **[WhisperX Word-Aligned STT](https://github.com/m-bain/whisperX)** | `whisperx` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7880` | **`webui`**, `terminal` | Batched Whisper transcription with wav2vec2 word-level timestamps & diarization |

<a id="audio"></a>
## 🎵 Audio & Music (14)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🎵 **[ACE-Step 1.5 Music](https://github.com/ACE-Step/ACE-Step-1.5)** | `ace-step` | `python_git` (Py 3.11) | 4 GB / 12 GB | ✓ Supported | `7866` | **`webui`** | Open-source local song & music generation with lyrics, vocals & styles |
| 🔊 **[AudioLDM 2 Text-to-SFX & Music](https://audioldm.github.io/audioldm2/)** | `audioldm2-sfx` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7938` | **`webui`** | Versatile ungated text-to-foley, sound effects & music diffusion (3 CVSSP models) |
| ✨ **[AudioSR 48kHz Super-Resolution](https://audioldm.github.io/audiosr/)** | `audiosr-upscale` | `python_pkg` (Py 3.10) | 4 GB / 6 GB | ✓ Supported | `7942` | **`webui`** | Upscale muffled 8–16 kHz speech, music & SFX to crisp 48 kHz Hi-Fi with spectrogram proof |
| 🔊 **[Bark Generative Audio](https://github.com/suno-ai/bark)** | `bark-audio` | `python_pkg` (Py 3.11) | 0 GB / 6 GB | ✓ Supported | `7902` | **`webui`**, `terminal` | Suno's transformer audio generator for expressive speech, singing, laughter & SFX |
| 🔇 **[DeepFilterNet3 Denoiser](https://github.com/Rikorose/DeepFilterNet)** | `deepfilternet` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7882` | **`webui`**, `terminal` | Real-time 48kHz AI speech & podcast noise removal (runs blazing fast on CPU!) |
| 🎚 **[Demucs Stem Separator](https://github.com/adefossez/demucs)** | `demucs` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7896` | **`webui`**, `terminal` | Split any song into vocals, drums, bass, guitar, piano & other stems |
| 🏷 **[LAION CLAP Audio Tagger](https://github.com/LAION-AI/CLAP)** | `clap-audio-search` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | `7944` | **`webui`** | Zero-shot sound, music genre, instrument & mood classifier with custom labels (CLIP for Audio) |
| 🎬 **[MMAudio Video-to-Audio Foley](https://hkchengrex.com/MMAudio/)** | `mmaudio-foley` | `python_git` (Py 3.11) | 6 GB / 8 GB | GPU Only | `7939` | **`webui`** | Synchronized AI foley & SFX generated directly from any video clip + text prompt |
| 🎹 **[MusicGen Studio](https://huggingface.co/facebook/musicgen-small)** | `musicgen-studio` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7876` | **`webui`**, `terminal` | Meta AI's text-to-music composer running cleanly in terminal (300M–1.5B) |
| 🎹 **[Spotify Basic Pitch Audio-to-MIDI](https://basicpitch.spotify.com/)** | `basic-pitch-midi` | `python_pkg` (Py 3.10) | 0 GB / 0 GB | ⚡ Fast | `7941` | **`webui`** | Polyphonic instrument & vocal transcription to MIDI + piano-roll & synth preview (CPU) |
| 🎵 **[Stable Audio Open 1.0 Studio](https://huggingface.co/stabilityai/stable-audio-open-1.0)** | `stable-audio-open` | `python_pkg` (Py 3.11) | 6 GB / 8 GB | ✓ Supported | `7937` | **`webui`** | Up to 47s 44.1 kHz stereo music loops, soundscapes & SFX on 8 GB VRAM |
| ⚡ **[TangoFlux Ultra-Fast 44.1kHz SFX](https://tangoflux.github.io/)** | `tangoflux-sfx` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7940` | **`webui`** | Crisp ungated 44.1 kHz stereo rectified-flow sound effects up to 30s in ~3 seconds |
| 🎛 **[UVR Audio Separator](https://github.com/nomadkaraoke/python-audio-separator)** | `audio-separator` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7881` | **`webui`**, `terminal` | Ultimate Vocal Remover (MDX-Net / RoFormer / VR) studio-quality stem isolation |
| 🪄 **[VoiceFixer Speech Restoration](https://github.com/haoheliu/voicefixer)** | `voicefixer-restore` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7943` | **`webui`** | Repair clipped, noisy, reverberant & historical speech recordings to 44.1 kHz studio audio |

<a id="3d"></a>
## 🧊 3D Generation (12)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🔧 **[3D Asset Inspector & Remesher](https://pymeshlab.readthedocs.io/)** | `mesh-optimizer-3d` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7959` | **`webui`** | Inspect, repair holes, decimate, smooth, unit-scale & convert GLB/OBJ/STL/PLY (CPU) |
| ◈ **[DSINE Surface Normals Studio](https://github.com/baegwangbin/DSINE)** | `dsine-normals-3d` | `python_git` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | `7956` | **`webui`** | CVPR 2024 ultra-sharp surface normal estimation for 3D assets, relighting & ControlNet |
| 📐 **[DUSt3R 3D Reconstruction](https://dust3r.europe.naverlabs.com)** | `dust3r` | `python_git` (Py 3.11) | 4 GB / 8 GB | ✓ Supported | `7905` | **`webui`** | Turn 2+ ordinary photos into dense 3D point clouds, meshes & camera poses |
| 🗿 **[Hunyuan3D-2 Studio](https://3d.hunyuan.tencent.com)** | `hunyuan3d-2` | `python_git` (Py 3.11) | 6 GB / 12 GB | GPU Only | `7903` | **`webui`** | Tencent's flagship high-resolution textured 3D asset generator from a single image |
| 💠 **[Microsoft TRELLIS 3D](https://trellis3d.github.io)** | `trellis-3d` | `python_git` (Py 3.11) | 12 GB / 16 GB | GPU Only | `7904` | **`webui`** | Structured 3D latents turning single images into GLB meshes & 3D Gaussian Splats |
| 🌌 **[Nerfstudio & Splatfacto 3DGS](https://docs.nerf.studio/)** | `nerfstudio-splat` | `python_pkg` (Py 3.11) | 6 GB / 8 GB | GPU Only | `7957` | **`webui`** | Local NeRF & 3D Gaussian Splatting training, .ply export & live interactive 3D viewer |
| 💠 **[OpenAI Shap-E Text & Image-to-3D](https://github.com/openai/shap-e)** | `shap-e-3d` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7954` | **`webui`** | Fast Text-to-3D & Image-to-3D vertex-colored meshes (.glb / .ply) + 360° GIF in ~4 GB VRAM |
| 🗻 **[Photo-to-3D Point Cloud & Mesh](https://github.com/mikedh/trimesh)** | `depth-to-3d-scene` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | `7958` | **`webui`** | Turn any single photograph into an interactive textured 3D .GLB mesh & .PLY point cloud |
| 🚀 **[Stable Fast 3D (SF3D)](https://stablefast3d.github.io)** | `stable-fast-3d` | `python_git` (Py 3.11) | 6 GB / 8 GB | GPU Only | `7879` | **`webui`**, `terminal` | Stability AI's sub-second single-image to UV-unwrapped PBR 3D mesh generator |
| 🧊 **[TripoSG High-Fidelity 3D](https://yg256li.github.io/TripoSG-Page/)** | `triposg-3d` | `python_git` (Py 3.11) | 6 GB / 8 GB | GPU Only | `7953` | **`webui`** | VAST-AI rectified-flow single-image 3D mesh generator (.glb / .obj) with interactive 3D viewer |
| 🧊 **[TripoSR 3D](https://github.com/VAST-AI-Research/TripoSR)** | `triposr` | `python_git` (Py 3.11) | 6 GB / 8 GB | ✓ Supported | `7864` | **`webui`**, `terminal` | Generate a textured 3D mesh (.glb / .obj) from a single photo in seconds |
| 🔄 **[Zero123++ 6-View Turntable](https://github.com/SUDO-AI-3D/zero123plus)** | `zero123plus-multiview` | `python_pkg` (Py 3.11) | 4 GB / 6 GB | ✓ Supported | `7955` | **`webui`** | Consistent 6-angle 3D turnaround sheet & split views from a single object image (8 GB ready) |

<a id="ocr"></a>
## 📄 Docs & OCR (10)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 📄 **[EasyOCR 80+ Language Studio](https://www.jaided.ai/easyocr/)** | `easyocr-studio` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | `7927` | **`webui`** | 80+ language scene & document OCR with multi-language picker, polygon overlay & CSV/JSON export |
| 📑 **[IBM Docling](https://docling-project.github.io/docling)** | `docling` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | `7883` | **`webui`**, `terminal` | Parse complex PDFs, DOCX, PPTX & scans into clean LLM-ready Markdown & JSON |
| ▤ **[IBM SmolDocling-256M OCR](https://huggingface.co/ds4sd/SmolDocling-256M-preview)** | `smoldocling-ocr` | `python_pkg` (Py 3.11) | 0 GB / 2 GB | ⚡ Fast | `7926` | **`webui`** | Ultra-compact 256M VLM for full pages, LaTeX math formulas, tables, code & charts (< 1 GB VRAM) |
| 📝 **[Marker PDF to Markdown](https://github.com/datalab-to/marker)** | `marker-pdf` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7884` | **`webui`**, `terminal` | High-accuracy scientific PDF, LaTeX equation & table converter to clean Markdown |
| ⚡ **[Microsoft MarkItDown](https://github.com/microsoft/markitdown)** | `markitdown` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7887` | **`webui`**, `terminal` | Instant zero-GPU conversion of PDF, Word, Excel, PowerPoint, HTML & ZIP to Markdown |
| ✍ **[Microsoft TrOCR Handwriting](https://huggingface.co/microsoft/trocr-base-handwritten)** | `trocr-handwriting` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7929` | **`webui`** | Transformer OCR specialized for cursive handwriting, notebooks & archival line scans |
| 📄 **[PaddleOCR Studio](https://github.com/PaddlePaddle/PaddleOCR)** | `paddleocr-studio` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7886` | **`webui`**, `terminal` | Ultra-lightweight multilingual OCR & document text extractor (CPU rocket!) |
| ∑ **[Pix2Text Math & Doc OCR](https://github.com/breezedeus/Pix2Text)** | `pix2text-math` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ⚡ Fast | `7925` | **`webui`** | Open-source Mathpix alternative — LaTeX equations, layouts, tables & multilingual OCR |
| ⚡ **[RapidOCR Ultra-Fast ONNX](https://rapidai.github.io/RapidOCRDocs/)** | `rapidocr-studio` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7928` | **`webui`**, `terminal` | Millisecond offline PP-OCRv4 text extraction on CPU — zero PyTorch required |
| ☀ **[Surya Multilingual OCR](https://github.com/datalab-to/surya)** | `surya-ocr` | `python_pkg` (Py 3.11) | 0 GB / 4 GB | ✓ Supported | `7885` | **`webui`**, `terminal` | 90+ language neural OCR, layout analysis, reading order & table recognition |

<a id="agents"></a>
## 🤖 Agents & RAG (5)

| Space | ID | Strategy | Min / Rec VRAM | CPU | Default Port | Launch Modes | Description |
|---|---|---|---|---|---:|---|---|
| 🧭 **[Browser-Use AI Agent](https://browser-use.com)** | `browser-use` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7889` | **`webui`**, `terminal` | Autonomous Playwright browser automation driven by your local or OpenAI LLM |
| 🤖 **[HuggingFace SmolAgents](https://huggingface.co/docs/smolagents)** | `smolagents-studio` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7888` | **`webui`**, `terminal` | Lightweight code-writing local AI agent powered by your own llama.cpp / OpenAI server |
| 🗂 **[Kotaemon Document RAG](https://cinnamon.github.io/kotaemon)** | `kotaemon-rag` | `python_git` (Py 3.10) | 0 GB / 0 GB | ⚡ Fast | `7906` | **`webui`** | Clean Gradio RAG workspace to chat with PDFs, citations & local vector search |
| 🔬 **[Local Deep Research](https://github.com/LearningCircuit/local-deep-research)** | `local-deep-research` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `5000` | **`webui`** | Iterative multi-source AI research assistant that produces cited deep-dive reports |
| 💻 **[Open Interpreter](https://openinterpreter.com)** | `open-interpreter` | `python_pkg` (Py 3.11) | 0 GB / 0 GB | ⚡ Fast | `7890` | **`webui`**, `terminal` | Natural-language local Python & data-analysis execution agent right in your terminal |
