# 音声文字起こし

PC内の音声・動画ファイルを、クラウドへ送らずに文字起こしするコマンドラインツールです。`faster-whisper`をCPUで実行し、TXT・SRT・VTT・JSONを出力します。

## 対応形式

MP3、WAV、M4A、FLAC、AAC、OGG、Opus、WebM、MP4、MOV、MKVなど。形式をデコードできない場合は、最新版のFFmpegを導入してください。

## 最初のセットアップ（macOS）

```bash
cd ~/Documents/projects/audio_transcriber
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

FFmpegが未導入なら、Homebrewを使う場合は次で導入できます。

```bash
brew install ffmpeg
```

## 使い方

仮想環境を有効にして、音声ファイルを指定します。

```bash
cd ~/Documents/projects/audio_transcriber
source .venv/bin/activate
python transcribe.py "/path/to/recording.m4a"
```

既定では日本語・`base`モデルを使い、入力ファイルと同じ場所に `recording.txt` と `recording.srt` を作ります。初回だけモデルのダウンロードにインターネット接続が必要です。

20分を超える音声は、既定で20分ごとに自動分割して処理します。分割境界の前後5秒は重ねて認識させ、出力では重複しないよう中央部分だけを採用します。数時間の録音でもメモリ使用量を抑え、途中で失敗しにくくするための仕組みです。分割にはFFmpegが必要です。

### 例

```bash
# 出力先・出力形式を指定
python transcribe.py ~/Desktop/interview.mp3 -o ~/Desktop/transcripts -f txt srt vtt json

# 英語、精度重視のsmallモデル
python transcribe.py ~/Desktop/meeting.wav -l en -m small

# フォルダ内の音声をまとめて処理（サブフォルダも含む）
python transcribe.py ~/Desktop/recordings --recursive

# 言語を自動判定
python transcribe.py ~/Desktop/audio.m4a -l auto

# 30分ごとに分割（既定は20分）。0を指定すると分割なし
python transcribe.py ~/Desktop/long-recording.m4a --chunk-minutes 30
```

## RTX PCでGPU処理する

このフォルダと文字起こし対象の音声をRTX搭載のWindowsまたはLinux PCへコピーします。NVIDIAドライバー、CUDA 12、cuDNN 9を導入してから、同様に仮想環境と依存関係をセットアップしてください。

```bash
python transcribe.py "recording.m4a" -m large-v3 --device cuda
```

既定でGPU向けの`float16`を使用します。VRAMが足りない場合は`--compute-type int8_float16`を指定してください。GPU実行には、CUDA 12のcuBLASとcuDNN 9が必要です。詳細は[faster-whisperの公式GPU要件](https://github.com/SYSTRAN/faster-whisper#gpu)を参照してください。

モデルは `tiny` → `base` → `small` → `medium` → `large-v3` の順に概ね高精度・低速・大容量になります。まずは `base` が無難です。

## プライバシー

音声そのものは外部サービスへ送信しません。Whisperモデルは初回にダウンロードされ、以後はローカルで処理されます。
