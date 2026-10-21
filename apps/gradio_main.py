import sys
import io
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import gradio as gr
print("⏳ Đang khởi động VieNeu-TTS... Vui lòng chờ...")
import soundfile as sf
import tempfile
from vieneu import Vieneu
import os
import time
import numpy as np
import threading
from vieneu_utils.core_utils import join_audio_chunks, env_bool, gaps_to_silence
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps

# PDF text extraction
try:
    import fitz  # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False
    fitz = None

from apps.srt_speech import srt_to_speech
from apps.user_voices import (
    load_user_voices, save_user_voice, delete_user_voice, list_user_voices, supports_saving,
)
from apps.ui_utils import (
    _format_duration,
    wrap_with_estimate,
    cleanup_gpu_memory,
    validate_audio_duration,
)
from apps.ui_constants import (
    theme,
    css,
    head_html,
)

HAS_GPU = False
try:
    import torch
    HAS_GPU = torch.cuda.is_available() or (sys.platform == "darwin" and torch.backends.mps.is_available())
except ImportError:
    pass

filtered_backbones = {}
def _watermark_available() -> bool:
    """True only when the Resemble `resemble-perth` watermarker can be used.

    The PyPI package literally named `perth` is an unrelated threading helper;
    the SDK's `_init_watermarker` falls back to *no* watermark in that case, so
    the UI must not claim the audio is watermarked (issue #191).
    """
    try:
        import perth  # provided by `resemble-perth` (pip install vieneu[watermark])
        return getattr(perth, "PerthImplicitWatermarker", None) is not None
    except Exception:
        return False


# VieNeu-TTS v3 Turbo — the DEFAULT on both CPU and GPU (first entry = default in the UI).
# CPU runs the fp32 ONNX graphs (maximum quality); GPU runs PyTorch.
filtered_backbones["VieNeu-TTS-v3-Turbo"] = {
    "repo": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
    "precision": "fp32",
    "supports_streaming": False,
    "description": (
        "🆕 v3 Turbo — 48kHz, bản mặc định. Giọng mặc định dùng speaker token (ổn định hơn); Voice Cloning "
        "clone từ audio mẫu; tag cảm xúc [cười]/[hắng giọng]/[thở dài] (thử nghiệm)."
        + ("" if HAS_GPU else " Trên CPU chạy ONNX fp32 (chất lượng tối đa).")
    )
}
if not HAS_GPU:
    filtered_backbones["VieNeu-TTS-v3-Turbo (int8)"] = {
        "repo": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
        "precision": "int8",
        "supports_streaming": False,
        "description": "v3 Turbo (int8) — 48kHz, backbone nén int8: nhanh hơn bản fp32 trên CPU có AVX-512/AVX-VNNI (CPU cũ không có VNNI có thể bị méo tiếng). Cùng giọng, cloning và tag cảm xúc như bản mặc định."
    }
# VieNeu-TTS v3 Nano (PREVIEW) — ONNX/CPU only. NOT the default: a 48M-param flow model for
# edge devices (Android, weak CPUs). Listed last so Turbo stays the first/default entry.
filtered_backbones["VieNeu-TTS-v3-Nano (preview)"] = {
    "repo": "pnnbao-ump/VieNeu-TTS-v3-Nano",
    "supports_streaming": False,
    "description": (
        "🪶 v3 Nano (PREVIEW, đang thử nghiệm) — 24kHz, model flow 48M tham số, chạy RẤT NHANH, dành cho "
        "edge device (Android) hoặc CPU yếu. Chất lượng KÉM HƠN NHIỀU so với v3 Turbo, nhất là tiếng Anh và "
        "câu song ngữ; chỉ 6 giọng có sẵn, KHÔNG clone giọng; còn nhiều thiếu sót. Chỉ dùng khi thực sự cần "
        "tốc độ hoặc deploy trên điện thoại."
    )
}

BACKBONE_CONFIGS = filtered_backbones

# --- 1. MODEL CONFIGURATION ---
# Global model instance
tts = None
current_backbone = None
model_loaded = False
PRESET_VOICES_CACHE = []  # List of all voices (tuples or strings)
CONV_VOICES_CACHE = []    # Filtered list for conversation (podcast=True)


def _sort_voices(tts, voices):
    """Dropdown order: editors' picks (``featured`` 1..N in the voices JSON, already
    ⭐-labelled by the SDK) first in that order, then everything else A-Z."""
    presets = getattr(tts, "_preset_voices", {}) or {}

    def _key(v):
        label, v_id = (v[0], v[1]) if isinstance(v, tuple) else (v, v)
        rank = presets.get(v_id, {}).get("featured") if isinstance(presets.get(v_id), dict) else None
        return (rank is None, rank or 0, str(label))

    voices.sort(key=_key)
MAX_SPEAKERS = 8          # Max concurrent speakers in conversation tab

def get_available_devices() -> list[str]:
    """Get list of available devices for current platform."""
    devices = ["Auto", "CPU"]
    
    try:
        import torch
        if sys.platform == "darwin" and torch.backends.mps.is_available():
            devices.append("MPS")
        elif torch.cuda.is_available():
            devices.append("CUDA")
    except ImportError:
        pass

    return devices

def get_model_status_message() -> str:
    """Reconstruct status message from global state"""
    if not model_loaded or tts is None:
        return "⏳ Chưa tải model."
    dev = getattr(getattr(tts, "engine", None), "device", None)
    device_info = str(getattr(dev, "type", dev) or "cpu")
    return (
        f"✅ Model đã tải thành công!\n\n"
        f"🦜 Backbone: {current_backbone}\n"
        f"🖥️ Device: {device_info}\n"
        f"🎵 Sample rate: {getattr(tts, 'sample_rate', '?')} Hz"
    )

def restore_ui_state():
    """Update UI components based on persistence"""
    global model_loaded
    msg = get_model_status_message()
    return (
        msg, 
        gr.update(interactive=model_loaded), # btn_generate
        gr.update(interactive=model_loaded), # btn_generate_conv
        gr.update(interactive=False)         # btn_stop
    )

def load_model(backbone_choice: str, device_choice: str):
    """Load the selected v3 backbone and refresh every voice dropdown."""
    global tts, current_backbone, model_loaded, PRESET_VOICES_CACHE, CONV_VOICES_CACHE
    model_loaded = False # Ensure we don't try to use a half-loaded model

    slot_no_updates = [gr.update()] * MAX_SPEAKERS

    yield (
        "⏳ Đang tải model... Lưu ý: Quá trình này sẽ tốn thời gian. Vui lòng kiên nhẫn.",
        gr.update(interactive=False), # btn_generate
        gr.update(interactive=False), # btn_generate_conv
        gr.update(interactive=False), # btn_load
        gr.update(interactive=False), # btn_stop
        gr.update(), # voice_select
        gr.update(), # conv_tab
        *slot_no_updates
    )

    try:
        # Cleanup before loading new model
        if tts is not None:
            tts = None # Reset instead of del to avoid NameError if load fails
            cleanup_gpu_memory()

        backbone_config = BACKBONE_CONFIGS[backbone_choice]
        print(f"📦 Loading model: {backbone_config['repo']}")

        if "v3-Nano" in backbone_choice:
            # VieNeu v3 Nano: ONNX/CPU only (torch-free). Chosen explicitly by the
            # user for weak CPUs — never auto-selected.
            print("   🪶 Mode: v3 Nano (ONNX/CPU, 24 kHz)")
            tts = Vieneu(mode="v3nano", backbone_repo=backbone_config["repo"])
        else:
            # VieNeu v3 Turbo. CPU → ONNX Runtime; GPU → PyTorch. The backend is
            # auto-selected from the device inside Vieneu(mode="v3turbo"); ONNX
            # graphs are fetched from the model repo's onnx/ subfolder.
            print("   🆕 Mode: v3 Turbo (CPU=ONNX / GPU=PyTorch)")
            v3_device = "auto" if (device_choice != "CPU" and HAS_GPU) else "cpu"
            # precision only affects the CPU/ONNX path; the GPU path runs PyTorch.
            v3_precision = backbone_config.get("precision", "fp32")
            print(f"   🎚️  Precision: {v3_precision}")
            tts = Vieneu(
                mode="v3turbo",
                backbone_repo=backbone_config["repo"],
                device=v3_device,
                precision=v3_precision,
            )

        current_backbone = backbone_choice
        model_loaded = True
        success_msg = get_model_status_message()
        # Voices the user saved from the Voice Cloning tab (v3 only), on top of the built-ins.
        try:
            _saved = load_user_voices(tts)
            if _saved:
                print(f"   💾 Loaded {len(_saved)} saved voice(s): {', '.join(_saved)}")
        except Exception as _e:  # noqa: BLE001
            print(f"   ⚠️ Không đọc được giọng đã lưu: {_e}")

        # Prepare voice update
        try:
            # Get voices with descriptions for UI from SDK
            voices = tts.list_preset_voices()
        except Exception:
            voices = []

        has_voices = len(voices) > 0
        
        if has_voices:
            default_v = tts._default_voice
            
            # Helper to get values list
            is_tuple = (len(voices) > 0 and isinstance(voices[0], tuple))
            voice_values = [v[1] for v in voices] if is_tuple else voices
            
            if not default_v and voice_values:
                 default_v = voice_values[0]

            # Ensure default_v is in the list and selected correctly
            if default_v and default_v not in voice_values:
                if is_tuple:
                    # Try to find a nice description if possible, else use ID
                    voices.append((default_v, default_v))
                else:
                    voices.append(default_v)
            
            # Editors' picks first, then A-Z
            _sort_voices(tts, voices)

            voice_update = gr.update(choices=voices, value=default_v, interactive=True)

            PRESET_VOICES_CACHE = voices

            # Filter voices for conversation tab (podcast=True)
            # Handle both boolean True/False and string "True"/"False"
            def _check_podcast(v_id):
                val = tts._preset_voices.get(v_id, {}).get('podcast', True)
                if isinstance(val, str):
                    return val.strip().lower() == "true"
                return bool(val)

            CONV_VOICES_CACHE = [v for v in voices if _check_podcast(v[1])]

            slot_dd_update = gr.update(choices=CONV_VOICES_CACHE)
        else:
            msg = "⚠️ Không tìm thấy giọng mẫu nào. Vui lòng dùng Tab Voice Cloning."
            voice_update = gr.update(choices=[msg], value=msg, interactive=False)
            slot_dd_update = gr.update(choices=[])

        # Update all MAX_SPEAKERS slot dropdowns
        slot_updates = [slot_dd_update] * MAX_SPEAKERS

        yield (
            success_msg,
            gr.update(interactive=True), # btn_generate
            gr.update(interactive=True), # btn_generate_conv
            gr.update(interactive=True), # btn_load
            gr.update(interactive=False), # btn_stop
            voice_update,
            gr.update(visible=True), # conv_tab
            *slot_updates
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        model_loaded = False
        yield (
            f"❌ Lỗi khi tải model: {str(e)}",
            gr.update(interactive=False), # btn_generate
            gr.update(interactive=False), # btn_generate_conv
            gr.update(interactive=True), # btn_load
            gr.update(interactive=False), # btn_stop
            gr.update(), # voice_select
            gr.update(), # conv_tab
            *slot_no_updates
        )


def resolve_voice_id(v_id: str) -> str:
    """Robustly resolve voice ID, handling both display labels and internal IDs."""
    if not v_id:
        return v_id
    
    global PRESET_VOICES_CACHE
    if not PRESET_VOICES_CACHE:
        return v_id
        
    for item in PRESET_VOICES_CACHE:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            label, value = item[0], item[1]
            if v_id == value or v_id == label:
                return value
        else:
            if v_id == item:
                return item
            
    return v_id

# --- 2. DATA & HELPERS ---

# Phong cách đọc (style) đã bỏ trên v3 Turbo: style nằm sẵn trong reference
# (speaker embedding + ref codes) nên mọi lần sinh đều là giọng tự nhiên.


def synthesize_speech(text: str, voice_choice: str, custom_audio, mode_tab: str,
                      use_batch: bool, max_batch_size_run: int,
                      temperature: float, max_chars_chunk: int,
                      denoise_ref: bool = True, session_id: str = None):
    """Synthesize one text with a preset voice (preset_mode) or a cloned sample (custom_mode)."""
    _STOP_EVENT.clear()  # Reset for new generation

    if not model_loaded or tts is None:
        yield None, "⚠️ Vui lòng tải model trước!"
        return

    if not text or text.strip() == "":
        yield None, "⚠️ Vui lòng nhập văn bản!"
        return

    raw_text = text.strip()

    # Setup Reference
    yield None, "📄 Đang xử lý Reference..."

    try:
        ref_codes = None
        v3_speaker_emb = None

        if mode_tab == "preset_mode":
            if not voice_choice:
                raise ValueError("Vui lòng chọn giọng mẫu.")
            if "⚠️" in voice_choice:
                raise ValueError("Không có giọng mẫu khả dụng. Vui lòng chuyển sang Tab Voice Cloning.")

            # v3 presets carry a speaker embedding + reference codes.
            voice_data = tts.get_preset_voice(resolve_voice_id(voice_choice))
            v3_speaker_emb = voice_data['speaker_emb']
            ref_codes = voice_data.get('codes')

        elif mode_tab == "custom_mode":
            if custom_audio is None:
                raise ValueError("Vui lòng upload file Audio mẫu (Reference Audio)!")
            # Enroll once: (optionally) denoise + trim ≤8s → speaker embedding + ref codes.
            v3_speaker_emb, ref_codes = tts.encode_reference(custom_audio, denoise=denoise_ref)

        # Ensure numpy for inference
        if 'torch' in sys.modules:
            import torch
            if isinstance(ref_codes, torch.Tensor):
                ref_codes = ref_codes.cpu().numpy()

    except Exception as e:
        yield None, f"❌ Lỗi xử lý Reference Audio: {str(e)}"
        return

    # Split the text into chunks and run them through the batched serving engine
    # (vieneu.v3_turbo_serve) on CUDA so multiple chunks share each forward step.
    # Falls back to sequential generation on CPU / 1 chunk / batching disabled.
    _t0 = time.time()
    # v3 Nano shares this branch: its engine.infer(phonemes=, speaker_emb=, ref_codes=)
    # has the same shape (ref_codes = the voice's style tokens) and its device is
    # always CPU, so it takes the sequential path below.
    v3_label = "v3 Nano" if "nano" in (current_backbone or "").lower() else "v3 Turbo"
    yield None, f"⏳ Đang tổng hợp ({v3_label})..."
    sr_v3 = getattr(tts, "sample_rate", 48000)
    try:
        from vieneu_utils.phonemize_text import phonemize_text_with_emotions

        # Chia chunk theo TEXT đã normalize (không vụn), giữ
        # inline cues; phonemize TỪNG chunk khi dựng request.
        v3_chunks, v3_gaps = normalize_to_chunks_v3_with_gaps(raw_text, max_chars=max_chars_chunk)
        v3_bs = max(1, int(max_batch_size_run)) if use_batch else 1
        v3_engine_dev = getattr(getattr(tts, "engine", None), "device", None)
        v3_can_batch = (
            v3_bs > 1 and len(v3_chunks) > 1
            and v3_engine_dev is not None and v3_engine_dev.type == "cuda"
        )

        if v3_can_batch:
            from vieneu.v3_turbo_serve import V3TurboBatchEngine
            if getattr(tts, "_v3_batch_engine", None) is None:
                tts._v3_batch_engine = V3TurboBatchEngine(tts.engine)
            # Phonemize từng TEXT chunk (giữ inline cues) rồi gộp lô theo ĐỘ DÀI
            # phoneme (length bucketing): các prompt cùng cỡ vào chung lô để
            # giảm left-padding — đỡ tốn prefill và đỡ nhiễu số học do pad.
            # Kết quả được trả về đúng vị trí gốc nên khớp v3_gaps khi join.
            v3_phs = [phonemize_text_with_emotions(c) for c in v3_chunks]
            v3_order = sorted(range(len(v3_chunks)), key=lambda k: len(v3_phs[k]))
            v3_wavs = [None] * len(v3_chunks)
            for bi, i in enumerate(range(0, len(v3_order), v3_bs)):
                if _STOP_EVENT.is_set():
                    yield None, "⏹️ Đã dừng tạo giọng nói."
                    return
                idxs = v3_order[i:i + v3_bs]
                yield None, f"⚡ v3 Turbo: lô {bi + 1} ({len(idxs)} đoạn, batch size {v3_bs})..."
                reqs = [{"phonemes": v3_phs[j], "speaker_emb": v3_speaker_emb,
                         "ref_codes": ref_codes, "use_ref_codes": True} for j in idxs]
                for j, w in zip(idxs, tts._v3_batch_engine.generate_batch(
                        reqs, temperature=temperature, max_new_frames=300)):
                    v3_wavs[j] = w
            wav = join_audio_chunks(v3_wavs, sr=sr_v3, silence_ps=gaps_to_silence(v3_gaps))
        else:
            # CPU (ONNX) hoặc GPU khi tắt batch: xử lý TUẦN TỰ từng đoạn.
            # Gọi engine 1 lần / đoạn (giống nhánh batch nhưng tuần tự) để có
            # ĐÚNG 1 wav / đoạn -> khớp với v3_gaps khi join, đồng thời báo cho
            # người dùng đang xử lý đến đoạn nào + ước tính thời gian còn lại —
            # quan trọng trên CPU vì mỗi đoạn có thể mất nhiều giây.
            # (KHÔNG enumerate tts.infer(): infer() trả về 1 mảng đã ghép sẵn,
            #  lặp qua nó sẽ ra từng sample numpy.float32 -> len() ném lỗi.)
            total_v3 = len(v3_chunks)
            v3_wavs = []
            chunk_durations = []
            last_t = time.time()
            for i, chunk in enumerate(v3_chunks):
                if _STOP_EVENT.is_set():
                    yield None, "⏹️ Đã dừng tạo giọng nói."
                    return
                yield None, f"⏳ {v3_label}: Đang xử lý đoạn {i + 1}/{total_v3}..."
                ph = phonemize_text_with_emotions(chunk)
                chunk_wav = tts.engine.infer(
                    phonemes=ph, speaker_emb=v3_speaker_emb, ref_codes=ref_codes,
                    use_ref_codes=True, **_turbo_sampling_kwargs(temperature, max_new_frames=300))
                now = time.time()
                chunk_durations.append(now - last_t)
                last_t = now
                # Luôn append (kể cả rỗng) để v3_wavs khớp 1-1 với v3_chunks —
                # lọc bớt ở đây sẽ làm lệch v3_gaps khi join.
                v3_wavs.append(chunk_wav if chunk_wav is not None
                               else np.zeros(0, dtype=np.float32))
                done = i + 1
                if done < total_v3:
                    avg = sum(chunk_durations) / len(chunk_durations)
                    eta = avg * (total_v3 - done)
                    yield None, (
                        f"⏳ {v3_label}: Đã xong {done}/{total_v3} đoạn "
                        f"(ước tính còn lại: {_format_duration(eta)})... "
                        f"đang xử lý đoạn {done + 1}/{total_v3}"
                    )
            wav = join_audio_chunks(v3_wavs, sr=sr_v3, silence_ps=gaps_to_silence(v3_gaps))
    except Exception as e:
        yield None, f"❌ Lỗi tổng hợp ({v3_label}): {str(e)}"
        return
    if wav is None or len(wav) == 0:
        yield None, "❌ Không sinh được audio nào."
        return
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        sf.write(tmp.name, wav, sr_v3)
        out_path_v3 = tmp.name
    _dt = time.time() - _t0
    _spd = f", Tốc độ: {len(wav)/sr_v3/_dt:.2f}x realtime" if _dt > 0 else ""
    yield out_path_v3, f"✅ Hoàn tất! ({v3_label}, Thời gian: {_dt:.2f}s{_spd})"
    cleanup_gpu_memory()
    return

DEFAULT_CLONE_TEXT = "Xin chào, đây là giọng nói vừa được nhân bản từ đoạn audio mẫu của bạn. Nghe có giống không?"

synthesize_speech_with_estimate = wrap_with_estimate(synthesize_speech)

def synthesize_conversation_with_empty_estimate(*args):
    for audio_path, status in synthesize_conversation(*args):
        yield audio_path, status, ""

# --- CANCELLATION ---
# threading.Event is a mutable object: never reassigned, always the same reference.
# All threads share the exact same object — no scoping/serialization issues.
_STOP_EVENT = threading.Event()

# --- 3. CONVERSATION LOGIC ---

def _turbo_sampling_kwargs(temperature, **extra):
    """Sampling knobs only Turbo understands; Nano (flow matching) rejects them."""
    from vieneu.v3nano import V3NanoVieNeuTTS
    if isinstance(tts, V3NanoVieNeuTTS):
        return {}
    return {"temperature": temperature, **extra}


def _synthesize_conversation_v3(lines, mapping, temperature, max_chars_chunk, silence_duration):
    """v3 Turbo conversation: batch the WHOLE conversation at batch size 32.

    On CUDA every turn is split into
    chunks and ALL chunks across ALL turns are flattened into one request list, then
    fed to the V3 batched engine in groups of 32 — regardless of which speaker each
    chunk belongs to (each request carries its own speaker ref_codes + reserved
    token). Wavs are reassembled per turn (in order) and joined with inter-turn
    silence. On CPU (ONNX) turns run sequentially. Yields ``(audio_path, status)``.
    """
    global tts
    from collections import defaultdict
    from vieneu_utils.core_utils import join_audio_chunks, gaps_to_silence
    from vieneu_utils.phonemize_text import phonemize_text_with_emotions, normalize_to_chunks_v3_with_gaps
    # NOTE: KHÔNG import vieneu.v3_turbo_serve ở đây — module đó import torch ở cấp
    # module, nên trên bản cài CPU/macOS không-torch (ONNX) sẽ lỗi "No module named
    # 'torch'". Chỉ import bên trong nhánh CUDA bên dưới (nơi thực sự cần batch engine).

    sr = getattr(tts, "sample_rate", 48000)
    t0 = time.time()

    # Resolve each speaker → (speaker_emb, ref_codes), cached per speaker.
    def _voice_for(spk_name):
        cfg = mapping.get(spk_name.lower())
        v_id = (cfg or {}).get('voice') or tts._default_voice
        try:
            vd = tts.get_preset_voice(v_id)
        except Exception:
            vd = tts.get_preset_voice(tts._default_voice)
        emb = vd.get('speaker_emb')
        rc = vd.get('codes')
        if 'torch' in sys.modules:
            import torch
            if isinstance(rc, torch.Tensor):
                rc = rc.cpu().numpy()
        return (np.asarray(emb, dtype=np.float32) if emb is not None else None,
                np.asarray(rc) if rc is not None else None)

    # CPU (ONNX) has no batched engine → run sequentially, one turn at a time.
    dev = getattr(getattr(tts, "engine", None), "device", None)
    is_cuda = dev is not None and getattr(dev, "type", None) == "cuda"
    if not is_cuda:
        all_wavs = []
        for li, line in enumerate(lines):
            if _STOP_EVENT.is_set():
                yield None, "⏹️ Đã dừng hội thoại."
                return
            cfg = mapping.get(line['speaker'].lower())
            v_id = (cfg or {}).get('voice') or tts._default_voice
            yield None, f"⏳ [{li+1}/{len(lines)}] {line['speaker']}: {line['text'][:30]}..."
            try:
                wav = tts.infer(line['text'], voice=v_id, max_chars=max_chars_chunk,
                                **_turbo_sampling_kwargs(temperature))
            except Exception as e:
                print(f"❌ Lỗi câu {li+1}: {e}")
                continue
            if wav is not None and len(wav):
                all_wavs.append(wav)
                if li < len(lines) - 1 and silence_duration > 0:
                    all_wavs.append(np.zeros(int(sr * silence_duration), dtype=np.float32))
        if not all_wavs:
            yield None, "❌ Không thể tạo được âm thanh nào!"
            return
        yield None, "🪄 Đang ghép nối âm thanh..."
        final_wav = np.concatenate(all_wavs)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            sf.write(tmp.name, final_wav, sr)
            yield tmp.name, f"✅ Hoàn tất hội thoại! ({len(lines)} câu, {time.time()-t0:.1f}s, CPU tuần tự)"
        cleanup_gpu_memory()
        return

    voice_cache = {}
    reqs, req_line = [], []
    line_gaps = {}
    for li, line in enumerate(lines):
        key = line['speaker'].lower()
        if key not in voice_cache:
            voice_cache[key] = _voice_for(line['speaker'])
        spk_emb, ref_codes = voice_cache[key]
        # Chia chunk theo TEXT đã normalize, giữ inline cues, rồi
        # phonemize từng chunk. Hội thoại luôn dùng phong cách Tự nhiên.
        line_chunks, line_gaps[li] = normalize_to_chunks_v3_with_gaps(line['text'], max_chars=max_chars_chunk)
        for chunk in line_chunks:
            reqs.append({"phonemes": phonemize_text_with_emotions(chunk),
                         "speaker_emb": spk_emb, "ref_codes": ref_codes,
                         "use_ref_codes": True})
            req_line.append(li)

    if not reqs:
        yield None, "❌ Không có lời thoại để tổng hợp."
        return

    if getattr(tts, "_v3_batch_engine", None) is None:
        # Chỉ tới đây khi chạy trên CUDA → torch chắc chắn có sẵn.
        from vieneu.v3_turbo_serve import V3TurboBatchEngine
        tts._v3_batch_engine = V3TurboBatchEngine(tts.engine)

    BS = 32
    total_batches = (len(reqs) + BS - 1) // BS
    # Length bucketing: gộp lô theo độ dài phoneme để giảm left-padding; kết quả
    # đặt về đúng vị trí gốc nên vẫn khớp req_line khi gom theo lời thoại.
    req_order = sorted(range(len(reqs)), key=lambda k: len(reqs[k]["phonemes"]))
    wavs_flat = [None] * len(reqs)
    for bi, i in enumerate(range(0, len(req_order), BS)):
        if _STOP_EVENT.is_set():
            yield None, "⏹️ Đã dừng hội thoại."
            return
        idxs = req_order[i:i + BS]
        yield None, f"⚡ v3 Turbo hội thoại: lô {bi + 1}/{total_batches} ({len(idxs)} đoạn, batch 32)..."
        for j, w in zip(idxs, tts._v3_batch_engine.generate_batch(
                [reqs[k] for k in idxs], temperature=temperature, max_new_frames=300)):
            wavs_flat[j] = w

    # Reassemble per turn (in order), then join turns with inter-turn silence.
    by_line = defaultdict(list)
    for w, li in zip(wavs_flat, req_line):
        by_line[li].append(w)

    all_wavs = []
    for li in range(len(lines)):
        lw = join_audio_chunks(by_line[li], sr=sr, silence_ps=gaps_to_silence(line_gaps.get(li, []))) if by_line[li] else None
        if lw is None or len(lw) == 0:
            continue
        all_wavs.append(lw)
        if li < len(lines) - 1 and silence_duration > 0:
            all_wavs.append(np.zeros(int(sr * silence_duration), dtype=np.float32))

    if not all_wavs:
        yield None, "❌ Không thể tạo được âm thanh nào!"
        return

    yield None, "🪄 Đang ghép nối âm thanh..."
    final_wav = np.concatenate(all_wavs)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        sf.write(tmp.name, final_wav, sr)
        elapsed = time.time() - t0
        yield tmp.name, f"✅ Hoàn tất hội thoại! ({len(lines)} câu, {len(reqs)} đoạn, {elapsed:.1f}s, batch 32)"
    cleanup_gpu_memory()


def synthesize_conversation(
    script_text: str,
    *args
):
    """
    Synthesizes multi-speaker conversation from a script.

    Gradio passes speaker name boxes and voice dropdowns as individual positional args.
    Layout: args[0..MAX_SPEAKERS-1] = speaker names, args[MAX_SPEAKERS..2*MAX_SPEAKERS-1] = voice IDs,
    args[2*MAX_SPEAKERS] = silence_duration, args[2*MAX_SPEAKERS+1] = temperature,
    args[2*MAX_SPEAKERS+2] = max_chars_chunk, args[2*MAX_SPEAKERS+3] = session_id
    """
    speaker_names     = list(args[:MAX_SPEAKERS])
    speaker_voices    = list(args[MAX_SPEAKERS:MAX_SPEAKERS*2])
    silence_duration  = args[MAX_SPEAKERS * 2]
    temperature       = args[MAX_SPEAKERS * 2 + 1]
    max_chars_chunk   = args[MAX_SPEAKERS * 2 + 2]
    session_id        = args[MAX_SPEAKERS * 2 + 3] if len(args) > MAX_SPEAKERS * 2 + 3 else None

    global tts, model_loaded
    
    _STOP_EVENT.clear()
    
    if not model_loaded or tts is None:
        yield None, "⚠️ Vui lòng tải model trước!"
        return
        
    if not script_text or script_text.strip() == "":
        yield None, "⚠️ Vui lòng nhập kịch bản hội thoại!"
        return

    # 1. Parse Script
    lines = []
    for line in script_text.strip().split('\n'):
        if not line.strip(): continue
        if ':' in line:
            parts = line.split(':', 1)
            lines.append({'speaker': parts[0].strip(), 'text': parts[1].strip()})
        else:
            if lines:
                lines[-1]['text'] += " " + line.strip()
            else:
                lines.append({'speaker': 'Narrator', 'text': line.strip()})

    if not lines:
        yield None, "⚠️ Không tìm thấy lời thoại hợp lệ (định dạng Nhân vật: Lời thoại)!"
        return

    # 2. Build Speaker Mapping from individual slot components
    mapping = {}
    for name, voice in zip(speaker_names, speaker_voices):
        name = str(name).strip() if name else ""
        if not name: continue
        # Use lowercase key for robust matching
        v_id = resolve_voice_id(str(voice)) if voice else ""
        mapping[name.lower()] = {
            'type': 'Preset',
            'voice': v_id,
            'ref_text': ''
        }

    yield from _synthesize_conversation_v3(
        lines, mapping, temperature, max_chars_chunk, silence_duration
    )

def extract_speakers_from_script(script):
    """Find unique speakers and return gr.update() lists for the 8 slot components."""
    global CONV_VOICES_CACHE
    if not script:
        # Hide all slots
        name_updates = [gr.update(value="", visible=False)] * MAX_SPEAKERS
        dd_updates   = [gr.update(value=None, visible=False)] * MAX_SPEAKERS
        row_updates  = [gr.update(visible=False)] * MAX_SPEAKERS
        return name_updates + dd_updates + row_updates

    speakers = []
    seen = set()
    for line in script.strip().split('\n'):
        if ':' in line:
            s = line.split(':', 1)[0].strip()
            if s and s not in seen:
                seen.add(s)
                speakers.append(s)

    # Auto-match each speaker name to a preset voice
    def _best_match(name):
        if not CONV_VOICES_CACHE:
            return None
        
        name_l = name.lower()
        
        # 0. Manual overrides for specific common names
        overrides = {
            "phương": "Trúc Ly",
            "dũng": "Thanh Bình",
            "hùng": "Thái Sơn"
        }
        if name_l in overrides:
            target = overrides[name_l].lower()
            for v in CONV_VOICES_CACHE:
                label, value = (v[0], v[1]) if isinstance(v, tuple) else (v, v)
                if target in label.lower() or target in value.lower():
                    return value

        # 1. Try to find name in labels or values
        for v in CONV_VOICES_CACHE:
            label, value = (v[0], v[1]) if isinstance(v, tuple) else (v, v)
            if name_l == label.lower() or name_l == value.lower():
                return value
        
        # 2. Fuzzy match (contains)
        for v in CONV_VOICES_CACHE:
            label, value = (v[0], v[1]) if isinstance(v, tuple) else (v, v)
            if name_l in label.lower() or name_l in value.lower() or label.lower() in name_l or value.lower() in name_l:
                return value
        
        # 3. Default to first voice if no match
        first_voice = CONV_VOICES_CACHE[0]
        return first_voice[1] if isinstance(first_voice, tuple) else first_voice

    name_updates, dd_updates, row_updates = [], [], []
    for i in range(MAX_SPEAKERS):
        if i < len(speakers):
            name_updates.append(gr.update(value=speakers[i], visible=True))
            dd_updates.append(gr.update(value=_best_match(speakers[i]), choices=CONV_VOICES_CACHE, visible=True))
            row_updates.append(gr.update(visible=True))
        else:
            name_updates.append(gr.update(value="", visible=False))
            dd_updates.append(gr.update(value=None, choices=CONV_VOICES_CACHE, visible=False))
            row_updates.append(gr.update(visible=False))

    return name_updates + dd_updates + row_updates

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file using PyMuPDF (fitz)."""
    global HAS_FITZ, fitz
    if not HAS_FITZ:
        return "⚠️ PyMuPDF chưa được cài đặt. Vui lòng chạy: pip install PyMuPDF"
    try:
        doc = fitz.open(pdf_path)
        pages_text = []
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text and text.strip():
                pages_text.append(text.strip())
        doc.close()
        if not pages_text:
            return "⚠️ Không tìm thấy văn bản trong file PDF."
        full_text = "\n\n".join(pages_text)
        return full_text
    except Exception as e:
        return f"⚠️ Lỗi khi đọc PDF: {str(e)}"


with gr.Blocks(theme=theme, css=css, title="VieNeu-TTS", head=head_html) as demo:
    # Session ID for cancellation tracking
    session_id_state = gr.State("")

    with gr.Column(elem_classes="container"):
        gr.HTML("""
<div class="header-box">
    <h1 class="header-title">
        <span class="header-icon">🦜</span>
        <span class="gradient-text">VieNeu-TTS Studio</span>
    </h1>
    <div class="model-card-content">
        <div class="model-card-item">
            <strong>Models:</strong>
            <a href="https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo" target="_blank" class="model-card-link">VieNeu-TTS-v3-Turbo</a>
        </div>
        <div class="model-card-item">
            <strong>Repository:</strong>
            <a href="https://github.com/pnnbao97/VieNeu-TTS" target="_blank" class="model-card-link">GitHub</a>
        </div>
        <div class="model-card-item">
            <strong>Tác giả:</strong>
            <a href="https://www.facebook.com/pnnbao97" target="_blank" class="model-card-link">Phạm Nguyễn Ngọc Bảo</a>
        </div>
        <div class="model-card-item">
            <strong>Discord:</strong>
            <a href="https://discord.gg/yJt8kzjzWZ" target="_blank" class="model-card-link">Tham gia cộng đồng</a>
        </div>
    </div>
</div>
        """)
        
        # --- CONFIGURATION ---
        with gr.Group():
            with gr.Row():
                # "VieNeu-TTS-v3-Turbo" (fp32) is the first entry on both CPU and GPU, so it is
                # the default everywhere. The int8 Turbo build (CPU only) and v3 Nano (preview)
                # are opt-in choices listed after it.
                default_backbone = list(BACKBONE_CONFIGS.keys())[0]
                default_temp = 0.8
                # v3 Turbo batches chunks through the serving engine on CUDA.
                # 16 is safe on 8 GB cards; the slider goes to 64 for bigger GPUs.
                default_batch_size = 16

                backbone_select = gr.Dropdown(
                    list(BACKBONE_CONFIGS.keys()),
                    value=default_backbone,
                    label="🦜 Backbone"
                )
                device_choice = gr.Radio(get_available_devices(), value="Auto", label="🖥️ Device")
            
            gr.HTML("""
            <div class="warning-banner">
                <div class="warning-banner-title">
                    🦜 Gợi ý tối ưu hiệu năng
                </div>
                <div class="warning-banner-grid">
                    <div class="warning-banner-item">
                        <strong>🐆 Hệ máy GPU</strong>
                        <div class="warning-banner-content">
                            <b>VieNeu-TTS-v3-Turbo</b> — 48kHz, giọng mặc định ổn định, Voice Cloning và hỗ trợ các tag cảm xúc `[cười]` `[hắng giọng]` `[thở dài]` (riêng tag cảm xúc vẫn đang thử nghiệm). Nếu gặp lỗi hãy báo với chúng tôi tại: https://discord.com/invite/yJt8kzjzWZ.
                        </div>
                    </div>
                    <div class="warning-banner-item" style="background: #dcfce7; border-color: #86efac;">
                        <strong style="color: #15803d;">🐢 Hệ máy CPU</strong>
                        <div class="warning-banner-content" style="color: #166534;">
                            Máy <b>CPU</b> dùng bản mặc định <b>VieNeu-TTS-v3-Turbo</b> (ONNX, chất lượng tối đa). Bản <b>VieNeu-TTS-v3-Nano (preview)</b> chạy rất nhanh, dành cho edge device như Android hoặc CPU yếu, nhưng <b>chất lượng kém hơn nhiều</b> so với Turbo (nhất là tiếng Anh, song ngữ) — chỉ dùng khi thực sự cần tốc độ hoặc deploy trên điện thoại. Nano đang trong quá trình thử nghiệm nên còn nhiều thiếu sót.
                        </div>
                    </div>
                </div>
                <div style="margin-top: 12px; font-size: 0.85rem; color: #92400e; border-top: 1px dashed #fcd34d; padding-top: 8px;">
                    💡 <b>Mẹo:</b> Nếu máy bạn có GPU mà không thấy các phiên bản GPU hãy xem lại cách cài đặt uv sync --extra cuda
                </div>
            </div>
            """)

            gr.Markdown(
                "🆕 **VieNeu-TTS-v3-Turbo** đã **phát hành chính thức** — "
                "48kHz, giọng mặc định ổn định, **hỗ trợ Voice Cloning**.\n\n"
                "🎭 v3 Turbo **hỗ trợ các tag cảm xúc** `[cười]` `[hắng giọng]` `[thở dài]` "
                "(chèn trực tiếp vào văn bản) — riêng tính năng này vẫn **đang thử nghiệm**."
            )

            btn_load = gr.Button("🔄 Tải Model", variant="primary")
            model_status = gr.Markdown("⏳ Chưa tải model.")
        
        with gr.Row(elem_classes="container"):
            # --- INPUT ---
            with gr.Column(scale=3):
                with gr.Tabs() as main_input_tabs:
                    # --- TAB 1: SINGLE SPEAKER ---
                    with gr.Tab("🦜 Đọc truyện", id="single_tab") as single_tab:
                        with gr.Accordion("📄 Tải lên PDF để trích xuất văn bản", open=False):
                            gr.Markdown(
                                "Tải lên file PDF, văn bản sẽ được tự động trích xuất và điền vào ô bên dưới. "
                                "Bạn có thể chỉnh sửa lại trước khi tạo audio."
                            )
                            with gr.Row():
                                pdf_upload = gr.File(
                                    label="📄 Chọn file PDF",
                                    file_types=[".pdf"],
                                    file_count="single",
                                    type="filepath",
                                    scale=3,
                                )
                                btn_extract_pdf = gr.Button("📄 Trích xuất văn bản", variant="secondary", scale=1, min_width=150)
                            pdf_status = gr.Markdown(visible=False)
                        text_input = gr.Textbox(
                            label="Văn bản",
                            lines=8,
                            placeholder="Dán hoặc gõ văn bản cần đọc vào đây…",
                        )
                        
                        with gr.Row():
                            filter_gender = gr.Radio(
                                ["Tất cả", "Nam", "Nữ"],
                                value="Tất cả",
                                label="🚻 Giới tính",
                                scale=1,
                            )
                            filter_region = gr.Radio(
                                ["Tất cả", "Bắc", "Nam", "Trung"],
                                value="Tất cả",
                                label="🗺️ Vùng miền",
                                scale=1,
                            )
                        voice_select = gr.Dropdown(
                            choices=[], value=None, label="Giọng mẫu", allow_custom_value=True,
                            info="Giọng bạn lưu ở tab Voice Cloning cũng nằm trong danh sách này.",
                        )
                        btn_generate = gr.Button("🎵 Bắt đầu", variant="primary", scale=2, interactive=False)

                    # --- TAB 2: MULTI-SPEAKER CONVERSATION ---
                    with gr.Tab("🎭 Hội thoại", id="conv_tab", visible=False) as conv_tab:
                        conv_script_input = gr.Textbox(
                            label="Kịch bản hội thoại",
                            placeholder="Phương: Chào mọi người, mình là Phương...",
                            lines=10,
                            elem_classes="script-box",
                        )
                        
                        with gr.Row():
                            btn_detect_speakers = gr.Button("🔍 Quét nhân vật", size="sm", variant="secondary")
                            silence_slider = gr.Slider(minimum=0, maximum=3, value=0.3, step=0.1, label="⏱️ Khoảng lặng (giây)")

                        gr.Markdown("### 🎭 Cấu hình giọng đọc")
                        gr.Markdown("*Nhấn **Quét nhân vật** để tự động phát hiện và ánh xạ giọng đọc. Tải model trước để có danh sách giọng.*")

                        # Pre-build MAX_SPEAKERS speaker slot rows
                        speaker_name_boxes = []
                        speaker_voice_dds  = []
                        speaker_slot_rows  = []

                        for _i in range(MAX_SPEAKERS):
                            # Mặc định cho 3 nhân vật đầu tiên theo yêu cầu
                            _default_name = ""
                            _default_voice = None
                            _row_visible = False
                            
                            if _i == 0:
                                _default_name = "Phương"
                                _default_voice = "Ly"
                                _row_visible = True
                            elif _i == 1:
                                _default_name = "Dũng"
                                _default_voice = "Binh"
                                _row_visible = True
                            elif _i == 2:
                                _default_name = "Hùng"
                                _default_voice = "Sơn"
                                _row_visible = True
                            elif _i < 2:
                                _default_name = f"Nhân vật {_i+1}"
                                _row_visible = True

                            with gr.Row(visible=_row_visible) as _row:
                                _name = gr.Textbox(
                                    value=_default_name,
                                    label="👤 Nhân vật",
                                    interactive=False,
                                    scale=1,
                                    min_width=120
                                )
                                _dd = gr.Dropdown(
                                    choices=PRESET_VOICES_CACHE,
                                    value=_default_voice,
                                    label="🎤 Giọng đọc",
                                    interactive=True,
                                    scale=3,
                                    allow_custom_value=True
                                )
                            speaker_slot_rows.append(_row)
                            speaker_name_boxes.append(_name)
                            speaker_voice_dds.append(_dd)
                        
                        btn_generate_conv = gr.Button("🎭 Bắt đầu hội thoại", variant="primary", interactive=False)

                    # --- TAB 3: SRT → SPEECH (Vietnamese subtitles in, one audio out) ---
                    with gr.Tab("📝 SRT", id="srt_tab") as srt_tab:
                        gr.Markdown(
                            "Tải lên file **.srt tiếng Việt** (đã có lời và mốc thời gian): mỗi câu được đọc bằng "
                            "một giọng mẫu và ghép thành **một file audio** theo đúng mốc thời gian. Không dịch, không "
                            "ghép video — cần các thứ đó thì dùng <a href=\"https://www.vieneu.io/#/download\" target=\"_blank\">app VieNeu</a>. "
                            "Chỉ hỗ trợ VieNeu v3 (Turbo / Nano)."
                        )
                        srt_file = gr.File(label="📝 File phụ đề .srt", file_types=[".srt"], file_count="single", type="filepath")
                        srt_voice = gr.Dropdown(choices=[], value=None, label="Giọng mẫu", allow_custom_value=True)
                        with gr.Row():
                            srt_keep_timing = gr.Checkbox(
                                value=True, label="Giữ đúng mốc thời gian",
                                info="Chèn khoảng lặng theo phụ đề; câu nào đọc dài hơn khung thì câu sau lùi lại, không đè lên nhau. Bỏ chọn để nối liền các câu.",
                            )
                            srt_format = gr.Radio(["wav", "mp3"], value="wav", label="Định dạng xuất")
                        btn_generate_srt = gr.Button("🎵 Tạo audio từ SRT", variant="primary", interactive=False)
                        # Shipped sample so the expected .srt format is clear; clicking it
                        # loads the file into the uploader.
                        _srt_example = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "srt", "sample_vi.srt")
                        gr.Examples(
                            examples=[[_srt_example]],
                            inputs=[srt_file],
                            label="Ví dụ file .srt (bấm để nạp thử — số thứ tự, mốc thời gian, lời thoại)",
                        )

                    # --- TAB 4: VOICE CLONING (v3 Turbo / Nano) ---
                    with gr.Tab("🎤 Voice Cloning", id="clone_tab"):
                        gr.Markdown(
                            "ℹ️ **Voice Cloning (VieNeu-TTS v3).** Chỉ cần tải lên audio mẫu "
                            "3–5 giây; v3 clone trực tiếp từ audio, không cần nhập nội dung."
                        )
                        with gr.Group():
                            custom_audio = gr.Audio(label="Audio giọng mẫu (3-5 giây) (.wav)", type="filepath")
                            cloning_warning_msg = gr.Markdown(visible=False, elem_id="cloning-warning")
                            denoise_checkbox = gr.Checkbox(
                                value=True, label="🔇 Denoise audio mẫu",
                                info="Khử nhiễu nền + chuẩn hoá audio mẫu trước khi clone (khuyến nghị). Audio dài hơn 8 giây sẽ được cắt ngắn.",
                            )
                            _ref_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "audio_ref")
                            gr.Examples(
                                examples=[[os.path.join(_ref_dir, name)] for name in
                                          ("example.wav", "example_2.wav", "example_3.wav", "example_4.wav")],
                                inputs=[custom_audio],
                                label="Ví dụ mẫu để thử nghiệm clone giọng (v3 chỉ cần audio)"
                            )

                            gr.Markdown("""
                            **💡 Mẹo nhỏ:** Nếu kết quả Zero-shot Voice Cloning chưa như ý, bạn hãy cân nhắc **Finetune (LoRA)** để đạt chất lượng tốt nhất. 
                            Xem các script trong thư mục `finetune/` (chạy với `--help` để xem tham số).
                            """)

                        clone_text_input = gr.Textbox(
                            label="Văn bản đọc thử bằng giọng vừa clone",
                            lines=4,
                            value=DEFAULT_CLONE_TEXT,
                        )
                        btn_generate_clone = gr.Button("🎵 Tạo giọng nói", variant="primary", interactive=False)

                        with gr.Accordion("💾 Lưu giọng này vào danh sách giọng mẫu", open=True):
                            gr.Markdown(
                                "Đặt tên rồi bấm **Lưu giọng**: giọng sẽ có trong danh sách giọng mẫu của "
                                "**Đọc truyện, Hội thoại, SRT** và được giữ lại cho những lần mở app sau "
                                "(lưu trong thư mục `~/.vieneu`). Chỉ VieNeu v3 (Turbo / Nano) lưu được."
                            )
                            # Inputs on one line, the action button on its own line at its
                            # natural size: a button stretched to the height of two labelled
                            # textboxes looks like a slab and throws the row off balance.
                            with gr.Row():
                                clone_save_name = gr.Textbox(label="Tên giọng", placeholder="VD: Anh Tuấn", scale=2)
                                clone_save_desc = gr.Textbox(label="Mô tả (tuỳ chọn)", placeholder="nam, trầm, kể chuyện", scale=3)
                            btn_save_voice = gr.Button("💾 Lưu giọng", variant="secondary", size="sm", scale=0, min_width=160)
                            clone_save_status = gr.Markdown(visible=False)
                            # Saved voices: a label-less, container-less dropdown is exactly one
                            # control tall, so a small delete button lines up with it.
                            gr.Markdown("**Giọng đã lưu**", elem_classes="field-caption")
                            with gr.Row(elem_classes="inline-row"):
                                user_voice_dd = gr.Dropdown(choices=[], value=None, show_label=False, container=False, scale=4)
                                btn_delete_voice = gr.Button("🗑️ Xoá", variant="secondary", size="sm", scale=0, min_width=110)

                # Global Generation Settings
                with gr.Row():
                    use_batch = gr.Checkbox(
                        value=True, 
                        label="⚡ Batch Processing",
                        info="Gộp nhiều đoạn vào một lần forward. v3 Turbo: cần GPU CUDA. Trên CPU/ONNX tuỳ chọn này không có tác dụng."
                    )
                    max_batch_size_run = gr.Slider(
                        minimum=1,
                        maximum=64,
                        value=default_batch_size,
                        step=1,
                        label="📊 Batch Size (Generation)",
                        info="Số lượng đoạn văn bản xử lý cùng lúc. Giá trị cao = nhanh hơn nhưng tốn VRAM hơn. Giảm xuống nếu gặp lỗi Out of Memory."
                    )
                
                with gr.Accordion("⚙️ Cài đặt nâng cao (Generation)", open=False):
                    with gr.Row():
                        temperature_slider = gr.Slider(
                            minimum=0.1, maximum=1.5, value=default_temp, step=0.1,
                            label="🌡️ Temperature", 
                            info="Độ sáng tạo. Cao = đa dạng cảm xúc hơn nhưng dễ lỗi. Thấp = ổn định hơn."
                        )
                        max_chars_chunk_slider = gr.Slider(
                            minimum=128, maximum=512,
                            value=256, step=32,
                            label="📝 Max Chars per Chunk",
                            info="Độ dài tối đa mỗi đoạn xử lý (mặc định: 256)."
                        )
                
                # synthesize_speech(mode_tab=...): the story tab always reads a preset,
                # the Voice Cloning tab always clones from the uploaded sample.
                current_mode_state = gr.State("preset_mode")
                clone_mode_state = gr.State("custom_mode")
                
                with gr.Row():
                    btn_stop = gr.Button("⏹️ Dừng", variant="stop", scale=1, interactive=False)
            
            # --- OUTPUT ---
            with gr.Column(scale=2):
                audio_output = gr.Audio(
                    label="Kết quả",
                    type="filepath",
                    autoplay=True
                )
                with gr.Group():
                    status_output = gr.Textbox(
                        label="Trạng thái", 
                        elem_classes="status-box",
                        lines=2,
                        max_lines=10,
                        show_copy_button=True
                    )
                with gr.Group():
                    estimate_output = gr.Textbox(
                        label="Ước tính thời gian",
                        elem_classes="estimate-box",
                        lines=2,
                        max_lines=4,
                        show_copy_button=True
                    )
                download_btn = gr.DownloadButton(
                    "📥 Tải xuống file Audio",
                    variant="primary",
                    visible=False,
                    elem_classes="download-btn"
                )
                # Only claim a watermark when the real watermarker (resemble-perth) is importable —
                # otherwise the SDK silently skips watermarking (issue #191).
                gr.Markdown(
                    "<div style='text-align: center; color: #64748b; font-size: 0.8rem;'>🔒 Audio được đóng dấu bản quyền ẩn (Perth Watermarker) để định danh AI.</div>",
                    visible=_watermark_available(),
                )
        
        custom_audio.change(validate_audio_duration, inputs=[custom_audio], outputs=[cloning_warning_msg])
        
        load_event = btn_load.click(
            fn=load_model,
            inputs=[backbone_select, device_choice],
            outputs=[model_status, btn_generate, btn_generate_conv, btn_load, btn_stop, voice_select,
                     conv_tab,
                     *speaker_voice_dds]
        )

        # --- Voice Cloning tab: generate button + saved-voice list follow the model state ---
        def _user_voice_choices():
            names = list_user_voices(tts) if model_loaded else []
            return gr.update(choices=names, value=names[0] if names else None)

        def _after_model_load():
            return gr.update(interactive=bool(model_loaded)), _user_voice_choices()

        btn_load.click(lambda: gr.update(interactive=False), outputs=btn_generate_clone)
        load_event.then(_after_model_load, outputs=[btn_generate_clone, user_voice_dd])
        
        # --- Voice Filter ---
        def apply_voice_filter(gender: str, region: str):
            if not PRESET_VOICES_CACHE:
                return gr.update()
            filtered = []
            for item in PRESET_VOICES_CACHE:
                label = item[0] if isinstance(item, (list, tuple)) else item
                label_str = str(label)
                # Gender: "— Nam ·" or "— Nữ ·"
                if gender != "Tất cả":
                    if f"— {gender} ·" not in label_str and f"— {gender}·" not in label_str:
                        continue
                # Region: "· Bắc ·" or "· Nam ·" or "· Trung ·" or end of segment
                if region != "Tất cả":
                    if f"· {region} ·" not in label_str and f"· {region}·" not in label_str:
                        continue
                filtered.append(item)
            new_val = filtered[0][1] if filtered and isinstance(filtered[0], (list, tuple)) else (filtered[0] if filtered else None)
            return gr.update(choices=filtered, value=new_val)

        filter_gender.change(fn=apply_voice_filter, inputs=[filter_gender, filter_region], outputs=[voice_select])
        filter_region.change(fn=apply_voice_filter, inputs=[filter_gender, filter_region], outputs=[voice_select])

        # --- PDF Upload Event Handlers ---

        def on_pdf_upload(pdf_file):
            """Extract text from uploaded PDF and populate text input."""
            if not pdf_file:
                return gr.update(), gr.update(visible=False)
            extracted = extract_text_from_pdf(pdf_file)
            if extracted.startswith("⚠️"):
                return gr.update(), gr.update(value=extracted, visible=True)
            char_count = len(extracted)
            return (
                gr.update(value=extracted),
                gr.update(
                    value=f"✅ Đã trích xuất **{char_count:,}** ký tự từ file PDF. Bạn có thể chỉnh sửa văn bản bên dưới.",
                    visible=True
                )
            )

        pdf_upload.change(
            fn=on_pdf_upload,
            inputs=[pdf_upload],
            outputs=[text_input, pdf_status]
        )
        btn_extract_pdf.click(
            fn=on_pdf_upload,
            inputs=[pdf_upload],
            outputs=[text_input, pdf_status]
        )

        # --- Conversation Event Handlers ---
        # Scan speakers → update all 8 slot rows/names/dropdowns
        btn_detect_speakers.click(
            fn=extract_speakers_from_script,
            inputs=[conv_script_input],
            outputs=speaker_name_boxes + speaker_voice_dds + speaker_slot_rows
        )
        
        conv_gen_event = btn_generate_conv.click(
            fn=synthesize_conversation_with_empty_estimate,
            inputs=[conv_script_input,
                    *speaker_name_boxes,
                    *speaker_voice_dds,
                    silence_slider, temperature_slider, max_chars_chunk_slider,
                    session_id_state],
            outputs=[audio_output, status_output, estimate_output]
        )
        btn_generate_conv.click(lambda: gr.update(visible=False), outputs=[download_btn])
        btn_generate_conv.click(lambda: gr.update(interactive=True), outputs=btn_stop)
        conv_gen_event.then(lambda: gr.update(interactive=False), outputs=btn_stop)

        # --- Standard Generation Handlers ---
        gen_event = btn_generate.click(
            fn=synthesize_speech_with_estimate,
            inputs=[text_input, voice_select, custom_audio, current_mode_state,
                    use_batch, max_batch_size_run,
                    temperature_slider, max_chars_chunk_slider,
                    denoise_checkbox, session_id_state],
            outputs=[audio_output, status_output, estimate_output]
        )
        btn_generate.click(lambda: gr.update(visible=False), outputs=[download_btn])
        btn_generate.click(lambda: gr.update(interactive=True), outputs=btn_stop)
        gen_event.then(lambda: gr.update(interactive=False), outputs=btn_stop)

        # --- Voice Cloning: same synthesis path, clone mode, its own text box ---
        clone_gen_event = btn_generate_clone.click(
            fn=synthesize_speech_with_estimate,
            inputs=[clone_text_input, voice_select, custom_audio, clone_mode_state,
                    use_batch, max_batch_size_run,
                    temperature_slider, max_chars_chunk_slider,
                    denoise_checkbox, session_id_state],
            outputs=[audio_output, status_output, estimate_output]
        )
        btn_generate_clone.click(lambda: gr.update(visible=False), outputs=[download_btn])
        btn_generate_clone.click(lambda: gr.update(interactive=True), outputs=btn_stop)
        clone_gen_event.then(lambda: gr.update(interactive=False), outputs=btn_stop)

        # --- Save / delete a cloned voice as a preset ---
        def _refresh_voice_caches():
            """Recompute the dropdown lists after the preset table changed."""
            global PRESET_VOICES_CACHE, CONV_VOICES_CACHE
            try:
                voices = tts.list_preset_voices()
            except Exception:
                voices = []
            _sort_voices(tts, voices)
            PRESET_VOICES_CACHE = voices

            def _podcast(v_id):
                val = tts._preset_voices.get(v_id, {}).get("podcast", True)
                return val.strip().lower() == "true" if isinstance(val, str) else bool(val)

            CONV_VOICES_CACHE = [v for v in voices if _podcast(v[1] if isinstance(v, tuple) else v)]

        def _voice_list_updates(select_voice=None):
            """Updates for every preset dropdown: story (optionally selecting the new
            voice), SRT, and the conversation speaker slots (keep their values)."""
            story = gr.update(choices=PRESET_VOICES_CACHE, value=select_voice) if select_voice else gr.update(choices=PRESET_VOICES_CACHE)
            return [story, gr.update(choices=PRESET_VOICES_CACHE), *([gr.update(choices=CONV_VOICES_CACHE)] * MAX_SPEAKERS)]

        def _save_voice(audio_path, name, desc, denoise):
            no_change = [gr.update()] * (2 + MAX_SPEAKERS)
            if not model_loaded or tts is None:
                return [gr.update(value="⚠️ Vui lòng tải model trước!", visible=True), gr.update(), *no_change]
            if not supports_saving(tts):
                return [gr.update(value="⚠️ Chỉ VieNeu v3 (Turbo / Nano) mới lưu được giọng.", visible=True), gr.update(), *no_change]
            try:
                v_id = save_user_voice(tts, name, audio_path, denoise=bool(denoise), description=desc)
            except Exception as e:  # noqa: BLE001
                return [gr.update(value=f"❌ {e}", visible=True), gr.update(), *no_change]
            _refresh_voice_caches()
            msg = f"✅ Đã lưu giọng **{v_id}** — đã có trong danh sách giọng mẫu của Đọc truyện, Hội thoại và SRT."
            return [gr.update(value=msg, visible=True), _user_voice_choices(), *_voice_list_updates(select_voice=v_id)]

        btn_save_voice.click(
            fn=_save_voice,
            inputs=[custom_audio, clone_save_name, clone_save_desc, denoise_checkbox],
            outputs=[clone_save_status, user_voice_dd, voice_select, srt_voice, *speaker_voice_dds],
        )

        def _delete_voice(name):
            no_change = [gr.update()] * (2 + MAX_SPEAKERS)
            if not name:
                return [gr.update(value="⚠️ Chọn giọng cần xoá.", visible=True), gr.update(), *no_change]
            try:
                delete_user_voice(tts, name)
            except Exception as e:  # noqa: BLE001
                return [gr.update(value=f"❌ {e}", visible=True), gr.update(), *no_change]
            _refresh_voice_caches()
            return [gr.update(value=f"🗑️ Đã xoá giọng **{name}**.", visible=True), _user_voice_choices(), *_voice_list_updates()]

        btn_delete_voice.click(
            fn=_delete_voice,
            inputs=[user_voice_dd],
            outputs=[clone_save_status, user_voice_dd, voice_select, srt_voice, *speaker_voice_dds],
        )

        # --- Stop Button ---
        def request_stop():
            print("🛑 STOP REQUESTED via button click.")
            _STOP_EVENT.set()
            return None, "⏹️ Đã dừng tạo giọng nói.", "", gr.update(interactive=False)

        # Handler: set stop event + update UI
        # Note: We avoid cancels= here to prevent internal Gradio KeyError crashes,
        # relying instead on the frequent _STOP_EVENT.is_set() checks in the code.
        btn_stop.click(fn=request_stop, outputs=[audio_output, status_output, estimate_output, btn_stop])

        # --- Download Button Event Handlers ---
        def on_audio_generated(audio_path):
            """Show download button when audio is generated."""
            if audio_path and os.path.exists(audio_path):
                return gr.update(value=audio_path, visible=True)
            return gr.update(visible=False)

        # Connect to generation events (must be after gen_event/conv_gen_event are defined)
        gen_event.then(
            fn=on_audio_generated,
            inputs=[audio_output],
            outputs=[download_btn]
        )
        conv_gen_event.then(
            fn=on_audio_generated,
            inputs=[audio_output],
            outputs=[download_btn]
        )
        clone_gen_event.then(fn=on_audio_generated, inputs=[audio_output], outputs=[download_btn])

        # --- SRT → speech ---
        def _srt_voices():
            """The loaded model's presets for the SRT tab, fetched when the tab
            opens so the tab needs no plumbing into the model-load handler."""
            if not model_loaded or tts is None:
                return gr.update(choices=[], value=None), gr.update(interactive=False)
            try:
                voices = tts.list_preset_voices()
            except Exception:
                voices = []
            default_v = getattr(tts, "_default_voice", None)
            values = [v[1] if isinstance(v, tuple) else v for v in voices]
            if default_v not in values and values:
                default_v = values[0]
            return gr.update(choices=voices, value=default_v), gr.update(interactive=bool(values) and hasattr(tts, "infer_batch"))

        srt_tab.select(_srt_voices, outputs=[srt_voice, btn_generate_srt])

        def _srt_run(srt_path, voice_choice, keep_timing, fmt, use_batch_flag, batch_size):
            _STOP_EVENT.clear()
            # Same Batch Size slider as the other tabs (GPU only; CPU goes cue by cue).
            bs = max(1, int(batch_size)) if use_batch_flag else 1
            yield from srt_to_speech(
                tts, srt_path, resolve_voice_id(voice_choice), bool(keep_timing), fmt,
                stop_requested=_STOP_EVENT.is_set, batch_size=bs,
            )

        srt_gen_event = btn_generate_srt.click(
            fn=wrap_with_estimate(_srt_run),
            inputs=[srt_file, srt_voice, srt_keep_timing, srt_format, use_batch, max_batch_size_run],
            outputs=[audio_output, status_output, estimate_output],
        )
        btn_generate_srt.click(lambda: gr.update(visible=False), outputs=[download_btn])
        btn_generate_srt.click(lambda: gr.update(interactive=True), outputs=btn_stop)
        srt_gen_event.then(fn=on_audio_generated, inputs=[audio_output], outputs=[download_btn])
        # Also connect the stop button to hide download
        btn_stop.click(
            fn=lambda: gr.update(visible=False),
            outputs=[download_btn]
        )

        # Persistence: Restore UI state on load
        demo.load(
            fn=restore_ui_state,
            outputs=[model_status, btn_generate, btn_generate_conv, btn_stop]
        ).then(_after_model_load, outputs=[btn_generate_clone, user_voice_dd])

def main():
    # Cho phép override từ biến môi trường (hữu ích cho Docker)
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))

    # Check running in Colab
    is_on_colab = os.getenv("COLAB_RELEASE_TAG") is not None

    # Default:
    # - Colab: share=True (convenient)
    # - Docker/local: share=False (safe)
    share = env_bool("GRADIO_SHARE", default=is_on_colab)
    
    # If server_name is "0.0.0.0" and GRADIO_SHARE is not set, disable sharing
    if server_name == "0.0.0.0" and os.getenv("GRADIO_SHARE") is None:
        share = False

    # Optional login for a UI others can reach (Docker, LAN, Colab share link):
    # VIENEU_WEB_AUTH="user:password".
    auth = None
    creds = os.getenv("VIENEU_WEB_AUTH", "")
    if creds:
        user, sep, password = creds.partition(":")
        if not (user and sep and password):
            raise SystemExit("VIENEU_WEB_AUTH must look like 'user:password'")
        auth = (user, password)
    elif share or server_name not in ("127.0.0.1", "localhost", "::1"):
        where = "a public share link" if share else f"{server_name}:{server_port}"
        print(f"⚠️  The Web UI is reachable beyond this machine ({where}) with no login. "
              "Set VIENEU_WEB_AUTH=user:password to require one.")

    demo.queue().launch(server_name=server_name, server_port=server_port, share=share, auth=auth)

if __name__ == "__main__":
    main()
