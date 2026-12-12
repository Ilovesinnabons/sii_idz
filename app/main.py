import io
import os
import secrets
import tempfile
from contextlib import asynccontextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from starlette.middleware.sessions import SessionMiddleware

from .db import Analysis, SessionLocal, User, init_db
from .predictor import LABELS, MAIN, MODELS, STYLE, AnnotationError, Predictor, normalize
from .security import hash_password, validate_credentials, verify_password

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(BASE), "model"))
SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
MAX_AUDIO = 30 * 1024 * 1024
MAX_CSV = 1024 * 1024
AUDIO_EXT = (".mp3", ".wav", ".ogg", ".flac")

state = {}


@asynccontextmanager
async def lifespan(app):
    init_db()
    state["predictor"] = Predictor(MODEL_DIR)
    yield


app = FastAPI(title="Прогноз эмоциональной динамики музыки", lifespan=lifespan)
app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY, same_site="lax", max_age=7 * 24 * 3600)
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE, "templates"))
templates.env.filters["num"] = lambda x, d=4: f"{x:.{d}f}".replace(".", ",")
templates.env.filters["sec"] = lambda x: f"{x:g}".replace(".", ",")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def current_user(request: Request, db=Depends(get_db)):
    uid = request.session.get("uid")
    return db.get(User, uid) if uid else None


def to_login():
    return RedirectResponse("/login", status_code=303)


def own_analysis(db, user, analysis_id):
    a = db.get(Analysis, analysis_id)
    if user is None or a is None or a.user_id != user.id:
        raise HTTPException(status_code=404)
    return a


def render(request, name, **ctx):
    return templates.TemplateResponse(request, name, ctx, status_code=ctx.pop("status", 200))


# ---------------- Авторизация ----------------
@app.get("/register")
def register_form(request: Request, user=Depends(current_user)):
    if user:
        return RedirectResponse("/", status_code=303)
    return render(request, "register.html")


@app.post("/register")
def register(request: Request, username: str = Form(...), password: str = Form(...),
             password2: str = Form(...), db=Depends(get_db)):
    username = username.strip()
    error = validate_credentials(username, password)
    if not error and password != password2:
        error = "Пароли не совпадают."
    if not error:
        user = User(username=username, password_hash=hash_password(password))
        db.add(user)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            error = "Пользователь с таким логином уже есть."
    if error:
        return render(request, "register.html", error=error, username=username, status=400)
    request.session.clear()
    request.session["uid"] = user.id
    return RedirectResponse("/", status_code=303)


@app.get("/login")
def login_form(request: Request, user=Depends(current_user)):
    if user:
        return RedirectResponse("/", status_code=303)
    return render(request, "login.html")


@app.post("/login")
def login(request: Request, username: str = Form(...), password: str = Form(...), db=Depends(get_db)):
    user = db.scalar(select(User).where(User.username == username.strip()))
    if user is None or not verify_password(password, user.password_hash):
        return render(request, "login.html", error="Неверный логин или пароль.", username=username, status=400)
    request.session.clear()
    request.session["uid"] = user.id
    return RedirectResponse("/", status_code=303)


@app.post("/logout")
def logout(request: Request):
    request.session.clear()
    return to_login()


# ---------------- Анализ ----------------
def index_page(request, db, user, **ctx):
    items = db.scalars(select(Analysis).where(Analysis.user_id == user.id)
                       .order_by(Analysis.created_at.desc())).all()
    available = [(k, LABELS[k]) for k in state["predictor"].available]
    return render(request, "index.html", user=user, items=items, models=available, main=MAIN, **ctx)


@app.get("/")
def index(request: Request, user=Depends(current_user), db=Depends(get_db)):
    if user is None:
        return to_login()
    return index_page(request, db, user)


@app.post("/analyze")
def analyze(request: Request, title: str = Form(""), audio: UploadFile = File(...),
            annotation: UploadFile = File(...), models: list[str] = Form([]),
            user=Depends(current_user), db=Depends(get_db)):
    if user is None:
        return to_login()
    name = os.path.basename(audio.filename or "")
    ext = os.path.splitext(name)[1].lower()
    error = None
    if ext not in AUDIO_EXT:
        error = "Аудиофайл должен быть в формате MP3, WAV, OGG или FLAC."
    raw_audio = audio.file.read(MAX_AUDIO + 1)
    raw_csv = annotation.file.read(MAX_CSV + 1)
    if not error and len(raw_audio) > MAX_AUDIO:
        error = "Аудиофайл больше 30 МБ."
    if not error and len(raw_csv) > MAX_CSV:
        error = "Файл разметки больше 1 МБ."
    if not error:
        tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
        try:
            tmp.write(raw_audio)
            tmp.close()
            keys = set(models) | {MAIN, "naive"}
            result = state["predictor"].analyze(tmp.name, raw_csv, keys)
        except AnnotationError as e:
            error = str(e)
        finally:
            os.unlink(tmp.name)
    if error:
        return index_page(request, db, user, error=error, status=400)
    m = result["models"][MAIN]["metrics"] or {}
    mn = result["models"]["naive"]["metrics"] or {}
    a = Analysis(user_id=user.id, title=(title.strip() or name)[:200], audio_name=name[:255],
                 points=len(result["time"]), rmse_model=m.get("rmse"),
                 rmse_naive=mn.get("rmse"), skill_5s=m.get("skill_5s"), result=result)
    db.add(a)
    db.commit()
    return RedirectResponse(f"/analysis/{a.id}", status_code=303)


def shown(r, show):
    """Какие модели рисовать: выбранные пользователем или по умолчанию наивную и основную."""
    order = [k for k, *_ in MODELS if k in r["models"]]
    keys = [k for k in order if k in show] if show else []
    return keys or [k for k in ("naive", MAIN) if k in r["models"]]


@app.get("/analysis/{analysis_id}")
def analysis_page(request: Request, analysis_id: int, show: list[str] = Query([]),
                  user=Depends(current_user), db=Depends(get_db)):
    if user is None:
        return to_login()
    a = own_analysis(db, user, analysis_id)
    r = normalize(a.result)
    keys = shown(r, show)
    rows = [(k, r["models"][k]) for k, *_ in MODELS if k in r["models"]]
    rated = [e["metrics"]["rmse"] for _, e in rows if e["metrics"]]
    best = min(rated) if rated else None
    query = "&".join(f"show={k}" for k in keys)
    return render(request, "analysis.html", user=user, a=a, r=r, rows=rows, keys=keys,
                  best=best, main=MAIN, query=query, colors={k: STYLE[k][0] for k in STYLE})


@app.get("/analysis/{analysis_id}/plot.png")
def analysis_plot(analysis_id: int, show: list[str] = Query([]), user=Depends(current_user), db=Depends(get_db)):
    a = own_analysis(db, user, analysis_id)
    r = normalize(a.result)
    keys = shown(r, show)
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    for k, (axis, title) in enumerate([("valence", "Валентность"), ("arousal", "Возбуждение")]):
        ax[k].plot(r["time"], r[axis], "k-", lw=2.2, label="разметка")
        for key in keys:
            e = r["models"][key]
            color, ls = STYLE[key]
            if e["sliding"]:
                label = ("наивный прогноз на 5 с (разметка, сдвинутая на 5 с)" if key == "naive"
                         else f"{e['label']}: прогноз на 5 с")
                ax[k].plot(r["target_time"], e["sliding"][axis], color=color, ls=ls, lw=1.4, label=label)
            if e["final"] and r.get("future_time"):
                ax[k].plot([r["time"][-1]] + r["future_time"], [r[axis][-1]] + e["final"][axis],
                           color=color, ls=":", lw=2.2)
        if r.get("future_time"):
            ax[k].axvspan(r["time"][-1], r["future_time"][-1], color="#D2492A", alpha=0.07)
        ax[k].set_ylabel(title)
        ax[k].grid(alpha=0.3)
    ax[1].set_xlabel("Время, с  (пунктир в выделенной области — прогноз за пределами разметки)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/models")
def models_page(request: Request, user=Depends(current_user)):
    """Сравнение моделей на тестовой выборке DEAM (результаты эксперимента)."""
    if user is None:
        return to_login()
    rows = []
    try:
        with open(os.path.join(MODEL_DIR, "results.json"), encoding="utf-8") as fh:
            res = json.load(fh)
        with open(os.path.join(MODEL_DIR, "variants.json"), encoding="utf-8") as fh:
            var = json.load(fh)
    except FileNotFoundError:
        res, var = None, None
    if res:
        names = {"Наивный прогноз": "naive", "Линейная модель с признаками": "linear"}
        for name, x in res["results"].items():
            key = names.get(name)
            if name.startswith("LSTM с признаками"):
                continue
            if name.startswith("LSTM без признаков"):
                name = "Глубокая LSTM без признаков (ансамбль)"
            rows.append({"name": name, "key": key, "rmse": x["rmse"], "skill": x["skill_by_step"][-1],
                         "cv": x["valence"]["corr_change"], "ca": x["arousal"]["corr_change"], "params": None})
        for key, label in (("lstm1", "LSTM, 1 слой"), ("gru", "GRU, 1 слой"),
                           ("bilstm", "Двунаправленная LSTM"), ("deep_lstm", "Глубокая LSTM, 2 слоя (основная)")):
            if key in var:
                t = var[key]["test"]
                rows.append({"name": label, "key": "deep" if key == "deep_lstm" else key, "rmse": t["rmse"],
                             "skill": t["skill_by_step"][-1], "cv": t["valence"]["corr_change"],
                             "ca": t["arousal"]["corr_change"], "params": var[key]["params"]})
    info = res["info"] if res else None
    best = min(r["rmse"] for r in rows) if rows else None
    return render(request, "models.html", user=user, rows=rows, info=info, best=best)


@app.post("/analysis/{analysis_id}/delete")
def analysis_delete(analysis_id: int, user=Depends(current_user), db=Depends(get_db)):
    if user is None:
        return to_login()
    a = own_analysis(db, user, analysis_id)
    db.delete(a)
    db.commit()
    return RedirectResponse("/", status_code=303)
