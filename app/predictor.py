import csv
import json
import os
import sys
import threading

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import extract_features  # noqa: E402

# Модели в порядке показа: ключ, название, цвет и стиль линии на графике
MODELS = [
    ("naive", "Наивный прогноз", "#8A8FA3", "--"),
    ("linear", "Линейная модель с признаками", "#E08A1E", "-"),
    ("lstm1", "LSTM, 1 слой", "#2E6FA8", "-"),
    ("gru", "GRU, 1 слой", "#3A9A5B", "-"),
    ("bilstm", "Двунаправленная LSTM", "#8455B8", "-"),
    ("deep", "Глубокая LSTM, 2 слоя (основная)", "#D2492A", "-"),
]
MAIN = "deep"
LABELS = {k: lbl for k, lbl, _, _ in MODELS}
STYLE = {k: (c, ls) for k, _, c, ls in MODELS}


class AnnotationError(ValueError):
    """Ошибка во входных данных пользователя (показывается на странице)."""


def _head(y):
    y = keras.layers.Dense(2, name="increments")(y)
    return keras.layers.Lambda(lambda z: tf.cumsum(z, axis=1), name="cumsum")(y)


def build_network(kind, units, window, horizon, enc_dim, dec_dim, layers=2):
    """Те же архитектуры и имена слоёв, что в idz_lstm.build_lstm и variants.build_variant."""
    enc_in = keras.layers.Input((window, enc_dim), name="past")
    dec_in = keras.layers.Input((horizon, dec_dim), name="future_music")
    if kind == "deep":
        x, states = enc_in, []
        for k in range(layers):
            x, h, c = keras.layers.LSTM(units, return_sequences=True, return_state=True,
                                        dropout=0.1, name=f"encoder_{k + 1}")(x)
            states.append([h, c])
        y = dec_in
        for k in range(layers):
            y = keras.layers.LSTM(units, return_sequences=True, dropout=0.1,
                                  name=f"decoder_{k + 1}")(y, initial_state=states[k])
    elif kind == "lstm1":
        _, h, c = keras.layers.LSTM(units, return_state=True, dropout=0.1, name="encoder_1")(enc_in)
        y = keras.layers.LSTM(units, return_sequences=True, dropout=0.1, name="decoder_1")(dec_in, initial_state=[h, c])
    elif kind == "gru":
        _, h = keras.layers.GRU(units, return_state=True, dropout=0.1, name="encoder_1")(enc_in)
        y = keras.layers.GRU(units, return_sequences=True, dropout=0.1, name="decoder_1")(dec_in, initial_state=h)
    elif kind == "bilstm":
        _, hf, cf, hb, cb = keras.layers.Bidirectional(
            keras.layers.LSTM(units, return_state=True, dropout=0.1), name="encoder_bi")(enc_in)
        h = keras.layers.Concatenate(name="concat_h")([hf, hb])
        c = keras.layers.Concatenate(name="concat_c")([cf, cb])
        y = keras.layers.LSTM(2 * units, return_sequences=True, dropout=0.1, name="decoder_1")(dec_in, initial_state=[h, c])
    else:
        raise ValueError(kind)
    return keras.Model([enc_in, dec_in], _head(y))


def parse_annotation(raw: bytes, step: float):
    """CSV со столбцами time, valence, arousal (шаг 0,5 с, значения от −1 до 1)."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AnnotationError("Файл разметки должен быть в кодировке UTF-8.")
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 2:
        raise AnnotationError("Файл разметки пуст.")
    delim = ";" if lines[0].count(";") > lines[0].count(",") else ","
    rows = list(csv.reader(lines, delimiter=delim))
    header = [h.strip().lower() for h in rows[0]]
    try:
        it, iv, ia = header.index("time"), header.index("valence"), header.index("arousal")
    except ValueError:
        raise AnnotationError("В первой строке CSV должны быть заголовки time, valence, arousal.")
    t, y = [], []
    for n, r in enumerate(rows[1:], start=2):
        try:
            vals = [float(r[i].strip().replace(",", ".")) for i in (it, iv, ia)]
        except (ValueError, IndexError):
            raise AnnotationError(f"Строка {n}: ожидаются три числа.")
        t.append(vals[0])
        y.append(vals[1:])
    t, y = np.array(t), np.array(y, dtype=np.float32)
    if len(t) > 4000:
        raise AnnotationError("Слишком длинная разметка (больше 4000 отсчётов).")
    if not np.all(np.isfinite(y)) or np.abs(y).max() > 1.0:
        raise AnnotationError("Валентность и возбуждение должны быть в диапазоне от −1 до 1.")
    if t[0] < 0.25 or np.any(np.abs(np.diff(t) - step) > 0.01):
        raise AnnotationError(f"Время должно начинаться не раньше 0,25 с и идти с шагом {step:g} с.")
    return t, y


class Predictor:
    def __init__(self, model_dir):
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as fh:
            self.cfg = c = json.load(fh)
        tr = np.load(os.path.join(model_dir, "transform.npz"))
        self.mu, self.sd = tr["mu"], tr["sd"]
        self.pca_mean, self.pca_comp, self.pca_var = tr["pca_mean"], tr["pca_components"], tr["pca_var"]
        self.W, self.H, self.step, self.scale = c["window"], c["horizon"], c["step_sec"], c["scale"]
        enc_dim, dec_dim = 4 + c["n_pca"], c["n_pca"]

        def ensemble(kind, folder):
            nets = []
            for k in range(c["ensemble"]):
                path = os.path.join(folder, f"lstm_{k}.weights.h5")
                if not os.path.exists(path):
                    return None
                net = build_network(kind, c["units"], self.W, self.H, enc_dim, dec_dim, c.get("layers", 2))
                net.load_weights(path)
                nets.append(net)
            return nets

        self.nets = {"deep": ensemble("deep", model_dir)}
        vdir = os.path.join(model_dir, "variants")
        for kind in ("lstm1", "gru", "bilstm"):
            nets = ensemble(kind, os.path.join(vdir, kind))
            if nets:
                self.nets[kind] = nets
        lin = os.path.join(vdir, "linear.npz")
        self.linear = np.load(lin) if os.path.exists(lin) else None
        self.available = [k for k, *_ in MODELS
                          if k == "naive" or (k == "linear" and self.linear is not None) or k in self.nets]
        self.lock = threading.Lock()

    def transform(self, f):
        z = ((f - self.mu) / self.sd - self.pca_mean) @ self.pca_comp.T
        return (z / np.sqrt(self.pca_var)).astype(np.float32)

    def predict(self, key, A, F):
        """A: (N, W, 2) известная разметка, F: (N, W+H, k) признаки → (N, H, 2)."""
        last = A[:, -1:, :]
        if key == "naive":
            return np.repeat(last, self.H, axis=1)
        if key == "linear":
            X = np.concatenate([(A - last).reshape(len(A), -1), A[:, -1, :], F.reshape(len(F), -1)], axis=1)
            d = X @ self.linear["coef"].T + self.linear["intercept"]
            return d.reshape(-1, self.H, 2) + last
        enc = np.concatenate([A - last, np.repeat(last, self.W, axis=1), F[:, :self.W]], axis=2).astype(np.float32)
        dec = F[:, self.W:].astype(np.float32)
        with self.lock:
            P = np.mean([n.predict([enc, dec], verbose=0) for n in self.nets[key]], axis=0)
        return P / self.scale + last

    def analyze(self, audio_path, raw_csv, keys=None):
        import librosa
        keys = [k for k in self.available if keys is None or k in keys or k == MAIN]
        t, y = parse_annotation(raw_csv, self.step)
        W, H, step = self.W, self.H, self.step
        if len(t) < W:
            raise AnnotationError(f"Нужно не меньше {W} отсчётов разметки ({W * step:g} с).")
        try:
            duration = librosa.get_duration(path=audio_path)
        except Exception:
            raise AnnotationError("Не удалось прочитать аудиофайл.")
        if t[-1] > duration - 0.25:
            raise AnnotationError(f"Разметка ({t[-1]:g} с) длиннее аудиозаписи ({duration:.1f} с).")
        future = t[-1] + step * np.arange(1, H + 1)
        has_future = future[-1] <= duration - 0.25
        _, feats = extract_features.extract(audio_path, np.concatenate([t, future]) if has_future else t)
        fz = self.transform(feats)

        T = len(t)
        starts = list(range(W, T - H + 1))
        result = {"time": t.tolist(), "valence": y[:, 0].tolist(), "arousal": y[:, 1].tolist(),
                  "duration": float(duration), "main": MAIN, "windows": len(starts),
                  "target_time": [float(t[s + H - 1]) for s in starts],
                  "future_time": future.tolist() if has_future else None, "models": {}}
        if starts:
            A = np.stack([y[s - W:s] for s in starts])
            F = np.stack([fz[s - W:s + H] for s in starts])
            Y = np.stack([y[s:s + H] for s in starts])
            naive_h = float(np.sqrt(np.mean((Y[:, -1] - A[:, -1]) ** 2)))
        for key in keys:
            entry = {"label": LABELS[key], "sliding": None, "final": None, "metrics": None}
            if starts:
                P = self.predict(key, A, F)
                rm_h = float(np.sqrt(np.mean((Y[:, -1] - P[:, -1]) ** 2)))
                entry["sliding"] = {"valence": P[:, -1, 0].tolist(), "arousal": P[:, -1, 1].tolist()}
                entry["metrics"] = {"rmse": float(np.sqrt(np.mean((Y - P) ** 2))),
                                    "skill_5s": (1 - rm_h / naive_h) if naive_h > 0 else None}
            if has_future:
                Pf = self.predict(key, y[None, T - W:T], fz[None, T - W:T + H])[0]
                entry["final"] = {"valence": Pf[:, 0].tolist(), "arousal": Pf[:, 1].tolist()}
            result["models"][key] = entry
        return result


def normalize(r):
    """Приводит результат старого формата (одна модель) к текущему."""
    if "models" in r:
        return r
    out = {k: r[k] for k in ("time", "valence", "arousal", "duration")}
    out.update(main=MAIN, models={}, windows=(r.get("metrics") or {}).get("windows", 0),
               target_time=(r.get("sliding") or {}).get("time", []),
               future_time=(r.get("final") or {}).get("time"))
    m = r.get("metrics") or {}
    out["models"][MAIN] = {"label": LABELS[MAIN],
                           "sliding": {k: r["sliding"][k] for k in ("valence", "arousal")} if r.get("sliding") else None,
                           "final": {k: r["final"][k] for k in ("valence", "arousal")} if r.get("final") else None,
                           "metrics": {"rmse": m["rmse_model"], "skill_5s": m.get("skill_5s")} if m else None}
    if m:
        out["models"]["naive"] = {"label": LABELS["naive"], "sliding": None, "final": None,
                                  "metrics": {"rmse": m["rmse_naive"], "skill_5s": 0.0}}
    return out
