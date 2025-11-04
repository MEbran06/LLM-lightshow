#!/usr/bin/env python3
# ===============================================
# Hackathon 2025 — Balanced Feature + Command Dataset Builder (Mel-scale Version)
# ===============================================

import argparse, os
from pathlib import Path
import numpy as np
import librosa

# ---------------- CONFIG ----------------
SR = 44100             # sample rate
N_FFT = 2048           # FFT size
HOP = 512              # hop size
NUM_BANDS = 8          # LED frequency bands
FRAME_ENERGY_THRESH = 0.05   # skip silent frames (0–1 normalized)
SENSITIVITY = 1.0      # higher = fewer LEDs ON
SOFT_SILENCE = True     # if True, fade LEDs during silence

# ---------------- MEL BAND COMPUTATION ----------------
def compute_mel_bands(y):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))**2
    mel = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=NUM_BANDS, fmin=20, fmax=16000)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Normalize by percentile (robust to loudness)
    mel_norm = (mel_db - np.percentile(mel_db, 5, axis=1, keepdims=True)) / (
        np.percentile(mel_db, 95, axis=1, keepdims=True)
        - np.percentile(mel_db, 5, axis=1, keepdims=True)
        + 1e-9
    )
    mel_norm = np.clip(mel_norm, 0, 1)

    # Equalize each band's variance
    mel_norm = (mel_norm - mel_norm.mean(axis=1, keepdims=True)) / (
        mel_norm.std(axis=1, keepdims=True) + 1e-6
    )
    mel_norm = (mel_norm - mel_norm.min()) / (mel_norm.max() - mel_norm.min() + 1e-6)

    # Apply gentle gain increasing toward high frequencies
    freq_boost = np.linspace(1.0, 1.5, mel_norm.shape[0])
    mel_norm *= freq_boost[:, None]
    mel_norm = np.clip(mel_norm, 0, 1)

    return mel_norm

# ---------------- FRAME COMPRESSION ----------------
def compress_frames(bands, avg_n=1):
    if avg_n <= 1:
        return bands
    n_frames = bands.shape[1] // avg_n
    bands_c = np.zeros((bands.shape[0], n_frames))
    for i in range(n_frames):
        start = i * avg_n
        end = start + avg_n
        bands_c[:, i] = np.mean(bands[:, start:end], axis=1)
    return bands_c

# ---------------- COMMAND BUILDER ----------------
def build_grouped_commands_synced(bands, energy, energy_thresh, sensitivity):
    """
    For each frame:
      - If energy <= energy_thresh → optionally dim LEDs (soft silence)
      - Else use the same per-band, local median threshold rule as features.
    Returns one line per frame (<EOT> terminated).
    """
    out = []
    win = 5  # ± frames for local median

    for i in range(bands.shape[1]):
        # --- handle silence ---
        if energy[i] <= energy_thresh:
            if SOFT_SILENCE:
                strength = energy[i] / (energy_thresh + 1e-6)
                leds = " ".join(
                    ["1" if np.random.rand() < strength * v else "0" for v in bands[:, i]]
                ) + " <EOT>"
            else:
                leds = " ".join(["0"] * bands.shape[0]) + " <EOT>"
            out.append(leds)
            continue

        # --- active frame: same local-median rule as features ---
        row_bits = []
        for b in range(bands.shape[0]):
            local = bands[b, max(0, i - win): i + win + 1]
            band_thresh = float(np.median(local))
            row_bits.append("1" if bands[b, i] > band_thresh else "0")

        out.append(" ".join(row_bits) + " <EOT>")

    return out

# ---------------- PROCESS ONE SONG ----------------
def process_one(song_path: Path, out_dir: Path, avg_n: int, sensitivity: float):
    print(f"🎧 Processing {song_path.name}")
    y, _ = librosa.load(str(song_path), sr=SR, mono=True)
    if not np.allclose(y, 0.0):
        y = librosa.util.normalize(y)
    # pre-emphasis to balance highs
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])

    # compute Mel frequency bands
    bands = compute_mel_bands(y)
    bands_c = compress_frames(bands, avg_n=avg_n)

    # total energy (per frame)
    energy = np.sum(bands_c, axis=0)
    energy /= np.max(energy) + 1e-9

    # FEATURES
    feature_lines = []
    for i in range(bands_c.shape[1]):
        row = "<FRAME> "
        if energy[i] > FRAME_ENERGY_THRESH:
            for b, c in enumerate(bands_c[:, i]):
                band_thresh = np.median(bands_c[b, max(0, i - 3):i + 3])  # local median ±3 frames
                row += "HIGH " if c > band_thresh else "LOW "
            feature_lines.append(row + "<SEP>")

    # COMMANDS — perfectly synced with features
    command_lines = build_grouped_commands_synced(
        bands=bands_c,
        energy=energy,
        energy_thresh=FRAME_ENERGY_THRESH,
        sensitivity=sensitivity,
    )

    # save outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    base = song_path.stem
    (out_dir / f"{base}_features.txt").write_text("\n".join(feature_lines) + "\n")
    (out_dir / f"{base}_commands.txt").write_text("\n".join(command_lines) + "\n")

    # Report
    highs = sum(line.count("1") for line in command_lines)
    lows = sum(line.count("0") for line in command_lines)
    print(f"✅ Done → {base}_features.txt / {base}_commands.txt")
    print(f"   Frames: {len(feature_lines)} | HIGHs: {highs} | LOWs: {lows}\n")

# ---------------- MAIN ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--songs_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--avg_n", type=int, default=1)
    parser.add_argument("--sensitivity", type=float, default=SENSITIVITY)
    args = parser.parse_args()

    songs = sorted(Path(args.songs_dir).glob("*.wav"))
    if not songs:
        print("❌ No .wav files found in songs/")
        return

    for song in songs:
        process_one(song, Path(args.out_dir), args.avg_n, args.sensitivity)

if __name__ == "__main__":
    main()
