
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SR = 22050
HOP = 512
STEP = 0.5       
START = 15.0   

NAMES = (["rms", "centroid", "bandwidth", "rolloff", "flatness", "zcr", "onset"]
         + [f"mfcc{i}" for i in range(1, 14)]
         + [f"chroma{i}" for i in range(1, 13)]
         + [f"contrast{i}" for i in range(1, 8)])


def extract(path, times=None):
    """Признаки файла path в моменты times (с); по умолчанию — 15,0; 15,5; ... как в DEAM."""
    import librosa
    y, sr = librosa.load(path, sr=SR, mono=True)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    feats = np.vstack([
        librosa.feature.rms(S=S),
        librosa.feature.spectral_centroid(S=S, sr=sr),
        librosa.feature.spectral_bandwidth(S=S, sr=sr),
        librosa.feature.spectral_rolloff(S=S, sr=sr),
        librosa.feature.spectral_flatness(S=S),
        librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=HOP),
        librosa.onset.onset_strength(S=librosa.amplitude_to_db(S), sr=sr)[None, :],
        librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S**2, sr=sr)), n_mfcc=13),
        librosa.feature.chroma_stft(S=S**2, sr=sr),
        librosa.feature.spectral_contrast(S=S, sr=sr),
    ])
    frame_t = librosa.frames_to_time(np.arange(feats.shape[1]), sr=sr, hop_length=HOP)
    duration = len(y) / sr
    if times is None:
        times = np.arange(START, duration - 0.25 + 1e-6, STEP)
    times = np.asarray(times, dtype=np.float64)
    out = np.zeros((len(times), feats.shape[0]), dtype=np.float32)
    for i, t in enumerate(times):
        m = (frame_t >= t - 0.25) & (frame_t < t + 0.25)
        out[i] = feats[:, m].mean(axis=1) if m.any() else feats[:, -1]
    return times.astype(np.float32), out


def work(item):
    sid, path = item
    try:
        t, f = extract(path)
        return sid, t, f, None
    except Exception as e:
        return sid, None, None, str(e)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    files = []
    for dirpath, _, names in os.walk(root):
        for n in names:
            stem, ext = os.path.splitext(n)
            if ext.lower() == ".mp3" and stem.isdigit():
                files.append((stem, os.path.join(dirpath, n)))
    files.sort(key=lambda x: int(x[0]))
    print("Найдено mp3-файлов:", len(files))
    if not files:
        print("Не найдено ни одного файла вида 123.mp3 — проверьте путь.")
        return

    out, errors = {}, []
    t0 = time.time()
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (sid, t, f, err) in enumerate(ex.map(work, files, chunksize=4), 1):
            if err:
                errors.append((sid, err))
            else:
                out["t_" + sid] = t
                out["f_" + sid] = f
            if k % 50 == 0 or k == len(files):
                el = time.time() - t0
                print(f"{k}/{len(files)}  прошло {el/60:.1f} мин, осталось ~{el/k*(len(files)-k)/60:.1f} мин")

    np.savez_compressed("deam_librosa_features.npz", names=np.array(NAMES), **out)
    print("Готово: deam_librosa_features.npz")
    print("Композиций:", len(out) // 2, "| признаков:", len(NAMES), "| ошибок:", len(errors))
    for sid, err in errors[:5]:
        print("  ошибка в", sid, ":", err)


if __name__ == "__main__":
    main()
