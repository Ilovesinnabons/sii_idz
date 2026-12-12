
import argparse
import csv
import os


def find(root, name):
    for dirpath, _, files in os.walk(root):
        if "dynamic" in dirpath.lower() and "per each rater" not in dirpath.lower() and name in files:
            return os.path.join(dirpath, name)
    raise FileNotFoundError(f"{name} не найден в {root}")


def read_row(path, song_id):
    with open(path, encoding="utf-8") as fh:
        rows = csv.reader(fh)
        header = [h.strip() for h in next(rows)]
        for r in rows:
            if r and r[0].strip() == str(song_id):
                return header, [x.strip() for x in r]
    raise SystemExit(f"Композиция {song_id} не найдена в {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("deam_dir")
    ap.add_argument("song_id", type=int)
    ap.add_argument("--until", type=float, default=None)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args()
    hv, v = read_row(find(a.deam_dir, "valence.csv"), a.song_id)
    ha, ar = read_row(find(a.deam_dir, "arousal.csv"), a.song_id)
    out = a.out or f"{a.song_id}_annotation.csv"
    n = 0
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "valence", "arousal"])
        for col, val, aro in zip(hv[1:], v[1:], ar[1:]):
            if not val or not aro:
                break
            t = int(col.replace("sample_", "").replace("ms", "")) / 1000
            if a.until is not None and t > a.until:
                break
            w.writerow([f"{t:g}", val, aro])
            n += 1
    print(f"Записано {n} отсчётов в {out}")


if __name__ == "__main__":
    main()
