#!/usr/bin/env python3
"""Offline transcription for local audio/video files using faster-whisper."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


SUPPORTED_SUFFIXES = {
    ".aac", ".aif", ".aiff", ".flac", ".m4a", ".m4v", ".mkv", ".mov",
    ".mp3", ".mp4", ".ogg", ".opus", ".wav", ".webm", ".wma",
}
MODELS = ("tiny", "base", "small", "medium", "large-v3")


@dataclass
class Cue:
    start: float
    end: float
    text: str


def timestamp(seconds: float, separator: str = ",") -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}{separator}{milliseconds:03}"


def write_outputs(cues: list[Cue], input_file: Path, output_dir: Path, formats: set[str]) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / input_file.stem
    written: list[Path] = []

    if "txt" in formats:
        path = stem.with_suffix(".txt")
        path.write_text("\n".join(cue.text for cue in cues) + ("\n" if cues else ""), encoding="utf-8")
        written.append(path)
    if "srt" in formats:
        path = stem.with_suffix(".srt")
        blocks = [f"{number}\n{timestamp(cue.start)} --> {timestamp(cue.end)}\n{cue.text}" for number, cue in enumerate(cues, 1)]
        path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
        written.append(path)
    if "vtt" in formats:
        path = stem.with_suffix(".vtt")
        blocks = [f"{timestamp(cue.start, '.')} --> {timestamp(cue.end, '.')}\n{cue.text}" for cue in cues]
        path.write_text("WEBVTT\n\n" + "\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
        written.append(path)
    if "json" in formats:
        path = stem.with_suffix(".json")
        path.write_text(json.dumps({"source": str(input_file), "segments": [asdict(cue) for cue in cues]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def find_files(items: Iterable[str], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for item in items:
        path = Path(item).expanduser().resolve()
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            candidates = path.rglob("*") if recursive else path.glob("*")
            files.extend(candidate for candidate in candidates if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES)
        else:
            print(f"見つかりません: {path}", file=sys.stderr)
    return sorted(set(files))


def audio_duration(audio_file: Path) -> float:
    """Get duration without loading a long recording into Python memory."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("長時間ファイルの分割にはFFmpeg（ffprobeを含む）が必要です。")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(audio_file)],
        check=False, capture_output=True, text=True,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("音声の長さを取得できませんでした。ファイル形式を確認してください。") from exc
    if result.returncode or duration <= 0:
        raise RuntimeError("音声の長さを取得できませんでした。ファイル形式を確認してください。")
    return duration


def extract_chunk(source: Path, target: Path, start: float, duration: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("長時間ファイルの分割にはFFmpegが必要です。")
    # Decode each part into compact 16 kHz mono WAV. This bounds memory use even for multi-hour files.
    result = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-ss", str(start), "-i", str(source), "-t", str(duration),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-y", str(target)],
        check=False, capture_output=True, text=True,
    )
    if result.returncode or not target.exists() or target.stat().st_size == 0:
        raise RuntimeError("音声の分割に失敗しました。FFmpegとファイル形式を確認してください。")


def transcribe_audio(model, audio_file: Path, language: str | None, offset: float = 0) -> list[Cue]:
    segments, _ = model.transcribe(
        str(audio_file), language=language, vad_filter=True, beam_size=5,
        condition_on_previous_text=False,
    )
    cues: list[Cue] = []
    for segment in segments:
        text = segment.text.strip()
        if text:
            cue = Cue(offset + segment.start, offset + segment.end, text)
            cues.append(cue)
            print(f"  [{timestamp(cue.start, '.')}–{timestamp(cue.end, '.')}] {text}")
    return cues


def transcribe_file(model, audio_file: Path, language: str | None, chunk_seconds: int, overlap_seconds: int) -> list[Cue]:
    print(f"\n文字起こし中: {audio_file.name}")
    duration = audio_duration(audio_file)
    if not chunk_seconds or duration <= chunk_seconds:
        return transcribe_audio(model, audio_file, language)

    chunk_count = -(-int(duration) // chunk_seconds)
    print(f"  長さ {duration / 60:.1f} 分。{chunk_seconds // 60} 分ごとに {chunk_count} 分割して処理します。")
    cues: list[Cue] = []
    with tempfile.TemporaryDirectory(prefix="audio-transcriber-") as folder:
        temporary_directory = Path(folder)
        for number, core_start in enumerate(range(0, int(duration), chunk_seconds), 1):
            core_end = min(core_start + chunk_seconds, duration)
            source_start = max(0, core_start - overlap_seconds)
            source_end = min(duration, core_end + overlap_seconds)
            chunk = temporary_directory / f"chunk-{number:04}.wav"
            print(f"  分割 {number}/{chunk_count} を認識中…")
            extract_chunk(audio_file, chunk, source_start, source_end - source_start)
            for cue in transcribe_audio(model, chunk, language, source_start):
                # Keep only the centre of each chunk; overlap remains available as recognition context.
                midpoint = (cue.start + cue.end) / 2
                if core_start <= midpoint < core_end:
                    cues.append(cue)
    return cues


def patch_pyav_metadata_errors() -> None:
    """Bridge PyAV 19's removed keyword used by faster-whisper 1.2.x.

    PyAV 19 wheels for Python 3.14 no longer accept ``metadata_errors`` while
    faster-whisper still supplies it. Ignoring malformed metadata is optional
    for decoding; retrying without that keyword restores normal audio decoding.
    """
    import av

    original_open = av.open
    if getattr(original_open, "_audio_transcriber_compatible", False):
        return

    def compatible_open(*args, **kwargs):
        if "metadata_errors" not in kwargs:
            return original_open(*args, **kwargs)
        try:
            return original_open(*args, **kwargs)
        except TypeError as exc:
            if "unexpected keyword argument 'metadata_errors'" not in str(exc):
                raise
            compatible_kwargs = dict(kwargs)
            compatible_kwargs.pop("metadata_errors", None)
            return original_open(*args, **compatible_kwargs)

    compatible_open._audio_transcriber_compatible = True
    av.open = compatible_open


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PC内の音声・動画ファイルを、faster-whisperでローカル文字起こしします。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("inputs", nargs="+", help="音声・動画ファイル、または音声ファイルを含むフォルダ")
    parser.add_argument("-o", "--output-dir", type=Path, help="出力先（省略時は入力ファイルと同じ場所）")
    parser.add_argument("-m", "--model", choices=MODELS, default="base", help="Whisperモデル")
    parser.add_argument("-l", "--language", choices=("ja", "en", "auto"), default="ja", help="音声の言語")
    parser.add_argument("-f", "--format", choices=("txt", "srt", "vtt", "json"), nargs="+", default=("txt", "srt"), help="出力形式")
    parser.add_argument("-r", "--recursive", action="store_true", help="フォルダ入力でサブフォルダも検索")
    parser.add_argument("--chunk-minutes", type=int, default=20, help="この長さを超える音声を分割する分数。0で分割なし")
    parser.add_argument("--chunk-overlap", type=int, default=5, help="分割境界の前後に重ねる秒数")
    parser.add_argument("--cpu-threads", type=int, default=4, help="CPUスレッド数")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu", help="認識に使う装置。RTX PCではcuda")
    parser.add_argument("--compute-type", choices=("int8", "int8_float16", "float16", "float32"), help="計算精度。省略時は装置に適した値")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cpu_threads < 1 or args.chunk_minutes < 0 or args.chunk_overlap < 0:
        print("CPUスレッド数・分割時間・重複時間には0以上の値を指定してください。", file=sys.stderr)
        return 2
    files = find_files(args.inputs, args.recursive)
    if not files:
        print("対応する音声・動画ファイルが見つかりません。", file=sys.stderr)
        return 2
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("faster-whisper が未導入です。README.md のセットアップを実行してください。", file=sys.stderr)
        return 2

    patch_pyav_metadata_errors()
    print(f"モデルを準備中: {args.model}（初回はダウンロードされます）")
    compute_type = args.compute_type or ("float16" if args.device == "cuda" else "int8")
    model = WhisperModel(args.model, device=args.device, compute_type=compute_type, cpu_threads=args.cpu_threads)
    language = None if args.language == "auto" else args.language
    errors = 0
    for audio_file in files:
        try:
            cues = transcribe_file(model, audio_file, language, args.chunk_minutes * 60, args.chunk_overlap)
            destination = args.output_dir.resolve() if args.output_dir else audio_file.parent
            written = write_outputs(cues, audio_file, destination, set(args.format))
            print("保存しました: " + ", ".join(str(path) for path in written))
        except Exception as exc:  # Keep batch jobs running when one input is broken.
            errors += 1
            print(f"失敗: {audio_file.name}: {exc}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
