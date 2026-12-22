from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from utils.vid2wav import convert_media_to_wav

try:
    import onnxruntime as ort
    try:
        ort.preload_dlls()
    except Exception:
        pass
    ONNX_RUNTIME_IMPORT_ERROR = None
except Exception as exc:
    ort = None
    ONNX_RUNTIME_IMPORT_ERROR = exc

try:
    from audio_separator.separator import Separator
    AUDIO_SEPARATOR_IMPORT_ERROR = None
except Exception as exc:
    Separator = None
    AUDIO_SEPARATOR_IMPORT_ERROR = exc

BASE_DIR = Path(__file__).resolve().parent.parent
UVR_MODEL_DIR = BASE_DIR / "UVR_MODELS"
UVR_INSTRUMENT_MODEL = UVR_MODEL_DIR / "UVR-MDX-NET-Inst_HQ_4.onnx"
UVR_VOCAL_MODEL = UVR_MODEL_DIR / "UVR-MDX-NET-Voc_FT.onnx"
# Best vocal model that fits in 4 GB VRAM. One pass gives both stems; the MDX models above are the fallback.
ROFORMER_MODEL = UVR_MODEL_DIR / "vocals_mel_band_roformer.ckpt"
ROFORMER_CONFIG = ROFORMER_MODEL.with_suffix(".yaml")
UVR_BATCH_SIZE = 2


@dataclass(frozen=True)
class SourceStems:
    vocal_path: Path
    instrumental_path: Path | None
    has_background: bool

def roformer_available():
    return ROFORMER_MODEL.exists() and ROFORMER_CONFIG.exists()

def validate():
    if Separator is None:
        raise RuntimeError(f"audio-separator import failed: {type(AUDIO_SEPARATOR_IMPORT_ERROR).__name__}: {AUDIO_SEPARATOR_IMPORT_ERROR}")
    if not roformer_available() and not UVR_VOCAL_MODEL.exists():
        raise RuntimeError(f"Missing vocal model: {ROFORMER_MODEL} or {UVR_VOCAL_MODEL}")

def create_separator(output_dir, stem_name, batch_size=UVR_BATCH_SIZE, log=print):
    if ort is None:
        raise RuntimeError(f"ONNX Runtime import failed: {type(ONNX_RUNTIME_IMPORT_ERROR).__name__}: {ONNX_RUNTIME_IMPORT_ERROR}")
    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"UVR CUDAExecutionProvider is unavailable. Available providers: {providers}")
    separator = Separator(output_dir=str(output_dir), model_file_dir=str(UVR_MODEL_DIR), output_format="WAV", sample_rate=44100, use_soundfile=True, use_autocast=False, output_single_stem=stem_name, mdx_params={"hop_length": 1024, "segment_size": 256, "overlap": 0.25, "batch_size": batch_size, "enable_denoise": False})
    separator.load_model(model_filename=UVR_INSTRUMENT_MODEL.name if stem_name.lower() == "instrumental" else UVR_VOCAL_MODEL.name)
    provider = getattr(separator, "onnx_execution_provider", None)
    if provider and provider != ["CUDAExecutionProvider"]:
        raise RuntimeError(f"UVR selected {provider} instead of CUDAExecutionProvider")
    log(f"UVR CUDA: CUDAExecutionProvider | batch={batch_size}")
    return separator

def create_roformer(output_dir, log=print):
    # normalization_threshold=1.0 keeps the vocal at its level in the mix, so mix - vocal is the instrumental.
    separator = Separator(output_dir=str(output_dir), model_file_dir=str(UVR_MODEL_DIR), output_format="WAV", sample_rate=44100, use_soundfile=True, use_autocast=True, normalization_threshold=1.0, output_single_stem="Vocals", mdxc_params={"segment_size": 256, "override_model_segment_size": False, "batch_size": 1, "overlap": 2, "pitch_shift": 0})
    separator.load_model(model_filename=ROFORMER_MODEL.name)
    log(f"Roformer device: {separator.torch_device}")
    return separator

def flatten_paths(value):
    if isinstance(value, (str, Path)):
        return [Path(value)]
    if isinstance(value, dict):
        value = value.values()
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(flatten_paths(item))
        return result
    return []

def pick_stem_path(paths, name):
    key = name.lower()
    return next((path for path in paths if path.exists() and key in path.stem.lower()), None)

def mono_pair(source, vocal):
    length = min(len(source), len(vocal))
    source_mono = source[:length].mean(axis=1)
    vocal_mono = vocal[:length].mean(axis=1)
    projection = np.dot(source_mono, vocal_mono) / max(np.dot(vocal_mono, vocal_mono), 1e-12)
    return source_mono, vocal_mono, vocal_mono * projection

def rms(data):
    return float(np.sqrt(np.mean(data ** 2)))

def has_background(source_path, vocal_path):
    try:
        source = sf.read(source_path, dtype="float32", always_2d=True, stop=44100 * 30)[0]
        vocal = sf.read(vocal_path, dtype="float32", always_2d=True, stop=44100 * 30)[0]
        source, _, projected_vocal = mono_pair(source, vocal)
        residual = source - projected_vocal
        ratio = np.sqrt(np.mean(residual ** 2) / max(np.mean(source ** 2), 1e-12))
        return ratio > 0.2
    except Exception:
        return True

def apply_matched_gain(path, stem, sample_rate, reference_rms, stem_rms, reference_label, stem_label, adjustment_label):
    if reference_rms <= 0 or stem_rms <= 0:
        return path
    reference_db = 20 * np.log10(reference_rms)
    stem_db = 20 * np.log10(stem_rms)
    gain_db = reference_db - stem_db
    print(f"{reference_label}: {reference_db:+.2f} dBFS")
    print(f"{stem_label}: {stem_db:+.2f} dBFS")
    print(f"{adjustment_label}: {stem_db:+.2f} + ({reference_db:+.2f} - {stem_db:+.2f}) = {reference_db:+.2f} dBFS | gain={gain_db:+.2f} dB")
    matched = 0.98 * np.tanh(stem * (10 ** (gain_db / 20)) / 0.98)
    sf.write(path, matched, sample_rate, subtype="PCM_16")
    print(f"{stem_label} after match: {20 * np.log10(max(np.sqrt(np.mean(matched ** 2)), 1e-12)):+.2f} dBFS")
    return path

def match_source_volume(source_path, vocal_path):
    source, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    vocal, vocal_rate = sf.read(vocal_path, dtype="float32", always_2d=True)
    if sample_rate != vocal_rate or source.size == 0 or vocal.size == 0:
        return vocal_path
    _, vocal_mono, reference = mono_pair(source, vocal)
    return apply_matched_gain(vocal_path, vocal, vocal_rate, rms(reference), rms(vocal_mono), "Source vocal reference volume", "Separated vocal volume", "Volume adjustment")

def match_instrumental_volume(source_path, vocal_path, instrumental_path):
    source, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    vocal, vocal_rate = sf.read(vocal_path, dtype="float32", always_2d=True)
    instrumental, instrumental_rate = sf.read(instrumental_path, dtype="float32", always_2d=True)
    if sample_rate != vocal_rate or sample_rate != instrumental_rate:
        return instrumental_path
    source_mono, _, projected_vocal = mono_pair(source, vocal)
    return apply_matched_gain(instrumental_path, instrumental, instrumental_rate, rms(source_mono - projected_vocal), rms(instrumental), "Source instrumental reference volume", "Separated instrumental volume", "Instrumental adjustment")

def write_residual(source_path, vocal_path, output_path):
    source, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    vocal, _ = sf.read(vocal_path, dtype="float32", always_2d=True)
    length = min(len(source), len(vocal))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, source[:length] - vocal[:length], sample_rate, subtype="FLOAT")
    return output_path

def clear_wavs(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in output_dir.glob("*.wav"):
        try:
            item.unlink()
        except Exception:
            pass

def separate_roformer(input_path, output_dir, log=print, cleanup_gpu=lambda: None):
    """Return the vocal path, or None when the caller should use the MDX models instead."""
    if not roformer_available():
        return None
    clear_wavs(output_dir)
    log(f"Loading {ROFORMER_MODEL.name}")
    try:
        result = create_roformer(output_dir, log).separate(str(input_path))
        paths = [path if path.is_absolute() else output_dir / path for path in flatten_paths(result)]
        vocal_path = pick_stem_path(paths, "Vocals")
        if vocal_path:
            return vocal_path
        reason = "no vocal file was produced"
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
    cleanup_gpu()
    if not UVR_VOCAL_MODEL.exists():
        raise RuntimeError(f"Roformer separation failed: {reason}")
    log(f"Roformer failed ({reason}); using {UVR_VOCAL_MODEL.name} instead.")
    return None

def separate(input_path, model_path, output_dir, stem_name, retry_message, missing_message, log=print, cleanup_gpu=lambda: None):
    clear_wavs(output_dir)
    log(f"Loading {model_path.name}")
    separator = create_separator(output_dir, stem_name, log=log)
    try:
        result = separator.separate(str(input_path))
    except Exception as exc:
        if UVR_BATCH_SIZE <= 1 or "memory" not in str(exc).lower():
            raise
        log(retry_message)
        cleanup_gpu()
        result = create_separator(output_dir, stem_name, 1, log=log).separate(str(input_path))
    paths = flatten_paths(result)
    discovered = sorted(output_dir.glob("*.wav"), key=lambda path: path.stat().st_mtime, reverse=True)
    paths += [path for path in discovered if path not in paths]
    selected = pick_stem_path(paths, stem_name) or (paths[0] if paths else None)
    if not selected or not selected.exists():
        raise RuntimeError(missing_message)
    return selected

def ensure_source_stems(source_path, ffmpeg_path, inputs_dir, vocal_dir, inst_dir, log=print, cleanup_gpu=lambda: None):
    if not source_path or not Path(source_path).exists():
        raise RuntimeError("Source audio or video was not found.")
    if not ffmpeg_path:
        raise RuntimeError(f"FFmpeg was not found: {ffmpeg_path}")
    validate()
    source_wav = Path(inputs_dir) / "source.wav"
    convert_media_to_wav(source_path, source_wav, ffmpeg_path=ffmpeg_path, channels=2, sample_rate=44100, label="source")
    roformer_vocal = separate_roformer(source_wav, vocal_dir, log, cleanup_gpu)
    vocal_path = roformer_vocal or separate(source_wav, UVR_VOCAL_MODEL, vocal_dir, "Vocals", "UVR batch 2 memory error; retrying with batch 1...", f"{UVR_VOCAL_MODEL.name} did not produce Vocals.wav", log, cleanup_gpu)
    cleanup_gpu()
    background = has_background(source_wav, vocal_path)
    print(f"Source background detected: {'yes' if background else 'no'}")
    instrumental_path = None
    if roformer_vocal:
        if background:
            clear_wavs(inst_dir)
            instrumental_path = write_residual(source_wav, vocal_path, inst_dir / "Instrumental.wav")
    else:
        vocal_path = match_source_volume(source_wav, vocal_path)
    if background and not roformer_vocal:
        if not UVR_INSTRUMENT_MODEL.exists():
            raise RuntimeError(f"Missing instrument model: {UVR_INSTRUMENT_MODEL}")
        instrumental_path = separate(source_wav, UVR_INSTRUMENT_MODEL, inst_dir, "Instrumental", "UVR batch 2 memory error; retrying with batch 1...", f"{UVR_INSTRUMENT_MODEL.name} did not produce Instrumental.wav", log, cleanup_gpu)
        cleanup_gpu()
        instrumental_path = match_instrumental_volume(source_wav, vocal_path, instrumental_path)
    source_name = Path(source_path).stem
    vocal_path = vocal_path.rename(vocal_path.with_name(f"{source_name}-Voc.wav"))
    if instrumental_path:
        instrumental_path = instrumental_path.rename(instrumental_path.with_name(f"{source_name}-Inst.wav"))
        log(f"Instrumental: {instrumental_path}")
    else:
        log("Instrumental: not available (no instrument/BG detected)")
    log(f"Source vocal: {vocal_path}")
    return SourceStems(vocal_path, instrumental_path, background)

def run_target_uvr(target_path, ffmpeg_path, inputs_dir, target_vocal_dir, log=print, cleanup_gpu=lambda: None):
    if not target_path or not Path(target_path).exists():
        raise RuntimeError("Target voice file not found.")
    if not ffmpeg_path:
        raise RuntimeError(f"FFmpeg was not found: {ffmpeg_path}")
    validate()
    target_input = Path(inputs_dir) / "target.wav"
    convert_media_to_wav(target_path, target_input, ffmpeg_path=ffmpeg_path, channels=1, sample_rate=44100, label="target")
    selected = separate_roformer(target_input, target_vocal_dir, log, cleanup_gpu) or separate(target_input, UVR_VOCAL_MODEL, target_vocal_dir, "Vocals", "UVR batch 2 memory error; retrying target with batch 1...", "Voc_FT did not produce a cleaned target vocal.", log, cleanup_gpu)
    log(f"Clean target vocal: {selected}")
    cleanup_gpu()
    return selected