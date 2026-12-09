"""logitoscar - web app prediksi pemenang Best Picture Oscar.

Model: conditional logit. Koefisien dibaca dari coef.csv (hasil training di R),
tidak ada model .pkl. Lihat README.md untuk alur lengkap pipeline.

CARA JALAN
----------
    cd logitoscar
    /usr/bin/python3 -m uvicorn app.main:app --reload --port 8000
    buka http://localhost:8000

ENDPOINT
--------
    GET  /                     halaman utama (app/static/index.html)
    GET  /api/health           status: coef & data ada, key TMDB ada
    GET  /api/ceremonies       daftar ceremony (tahun, jumlah nomine, pemenang)
    GET  /api/replay/{cer}     peluang semua nomine satu ceremony lampau
    POST /api/predict          prediksi grup film baru via TMDB live
    GET  /api/metrics          angka evaluasi LOCO (dibaca dari reports/)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from fastapi import FastAPI, HTTPException          # noqa: E402
from fastapi.responses import FileResponse          # noqa: E402
from fastapi.staticfiles import StaticFiles         # noqa: E402
from pydantic import BaseModel                      # noqa: E402

import model                                        # noqa: E402

app = FastAPI(
    title="logitoscar",
    description="Prediksi pemenang Best Picture Oscar dengan conditional logit.",
    version="1.0.0",
)

STATIC = os.path.join(HERE, "static")
TRAIN = os.path.join(ROOT, "data", "data_train.csv")
REPORTS = os.path.join(ROOT, "reports")
LOCO = os.path.join(REPORTS, "09_loco.txt")
TRAIN_META = os.path.join(REPORTS, "05_train_meta.txt")

# Ceremony 99 (nominasi 2026) belum diumumkan. Ceremony 98 (satu Battle after
# Another) resmi per Oscar 2026, jadi sudah masuk agregat evaluasi.
FUTURE_CER = 99


# ---------------------------------------------------------------- halaman & status
@app.get("/")
def index():
    """Halaman utama."""
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/api/health")
def health():
    """Cek kesiapan: model, data, dan key TMDB."""
    info: dict = {
        "coef_ok": os.path.exists(model.COEF),
        "train_ok": os.path.exists(TRAIN),
    }
    if info["coef_ok"]:
        info["n_features"] = len(model.load_coef())
    if info["train_ok"]:
        rows = model.load_train()
        info["n_films"] = len(rows)
        info["n_ceremony"] = len({int(r["ceremony"]) for r in rows})
    try:
        import tmdb
        tmdb.load_key()
        info["tmdb_key"] = True
    except Exception:
        info["tmdb_key"] = False
    info["ready"] = info["coef_ok"] and info["train_ok"]
    return info


# ---------------------------------------------------------------- replay (ceremony lampau)
@app.get("/api/ceremonies")
def ceremonies():
    """Daftar ceremony untuk dropdown: tahun, jumlah nomine, pemenang asli."""
    rows = model.load_train()
    groups = model.groups(rows)
    out = []
    for c in sorted(groups):
        films = groups[c]
        winners = [f["film"] for f in films if int(f["winner"]) == 1]
        out.append({
            "ceremony": c,
            "year": int(films[0]["year_film"]),
            "n_nominee": len(films),
            "winner": winners[0] if winners else None,
            "future": c >= FUTURE_CER,
        })
    return out


@app.get("/api/replay/{ceremony}")
def replay(ceremony: int):
    """Peluang tiap nomine pada satu ceremony lampau, urut dari tertinggi."""
    coef = model.load_coef()
    try:
        result = model.replay_group(ceremony, coef)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"ceremony {ceremony} tidak ada")

    future = ceremony >= FUTURE_CER
    top1_hit = bool(result[0]["winner"]) if result else False
    return {
        "ceremony": ceremony,
        "future": future,
        # benar/salah top-1: apakah pemenang asli jadi peringkat 1 model
        "top1_correct": None if future else top1_hit,
        "films": [
            {
                "film": r["film"],
                "year": r["year_film"],
                "prob": round(r["prob"], 4),
                "winner": bool(r["winner"]),
                "rank": i,
            }
            for i, r in enumerate(result, start=1)
        ],
    }


# ---------------------------------------------------------------- prediksi grup baru
class FilmIn(BaseModel):
    title: str
    year: int | None = None
    imdb_id: str | None = None


class PredictIn(BaseModel):
    films: list[FilmIn]


@app.get("/api/predict/{ceremony}")
def predict_ceremony(ceremony: int):
    """Prediksi nominee satu ceremony dari data lokal (tanpa bocorkan pemenang).

    Dipakai mode "predict the next ballot": user memilih ceremony yang nominenya
    sudah ada (termasuk ceremony terakhir yang pemenangnya belum diumumkan),
    dan model me-ranking nominee itu tanpa label pemenang.
    """
    rows = model.load_train()
    groups = model.groups(rows)
    if ceremony not in groups:
        raise HTTPException(status_code=404, detail=f"ceremony {ceremony} tidak ada")

    films = groups[ceremony]
    coef = model.load_coef()
    # replay_group sudah melakukan skor + softmax; kita buang field winner
    ranked = model.replay_group(ceremony, coef)
    future = ceremony >= FUTURE_CER
    return {
        "ceremony": ceremony,
        "year": int(films[0]["year_film"]),
        "future": future,
        "films": [
            {
                "film": r["film"],
                "year": r["year_film"],
                "prob": round(r["prob"], 4),
                "rank": i,
            }
            for i, r in enumerate(ranked, start=1)
        ],
    }


@app.get("/api/discover/{year}")
def discover_year(year: int):
    """Rank every film released in the given year that passes the contender filters.

    For a year the Academy has not voted on yet (2026 onward), there is no official
    nominee list, so the app builds its own candidate field from TMDB and ranks it.
    The filters and the count survive to the response so the page can be honest about
    what it actually looked at.
    """
    import discover as disc
    if not (1900 <= year <= 2100):
        raise HTTPException(status_code=400, detail="year out of range")
    try:
        metas, dropped = disc.build_group(year, max_films=60)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"TMDB fetch failed: {exc}")
    if len(metas) < 2:
        raise HTTPException(
            status_code=404,
            detail={"message": f"not enough films for {year} passed the filters",
                    "n_passed": len(metas), "n_dropped": len(dropped)},
        )
    coef = model.load_coef()
    result = model.predict_new_group(metas, coef)
    return {
        "year": year,
        "n_candidates": len(metas) + len(dropped),
        "n_passed": len(metas),
        "filters": disc.FILTER_TEXT,
        "films": [
            {
                "film": r["film"],
                "year": r["year"],
                "prob": round(r["prob"], 4),
                "rank": i,
                "raw": {
                    k: (round(v, 3) if isinstance(v, (int, float)) else v)
                    for k, v in r["raw"].items()
                    if k in ("budget", "revenue", "runtime", "vote_avg", "vote_cnt", "roi")
                },
            }
            for i, r in enumerate(result, start=1)
        ],
    }


@app.post("/api/predict")
def predict(body: PredictIn):
    """Mode lanjutan: prediksi dari daftar film bebas via TMDB live.

    Fetch TMDB untuk tiap film, bangun fitur, z-score per grup kandidat, ranking.
    Berguna untuk field yang belum ada di data (mis. nominee spekulatif).
    """
    import tmdb
    coef = model.load_coef()

    metas, errors = [], []
    for f in body.films:
        try:
            data = tmdb.resolve(f.title, f.year, imdb_id=f.imdb_id)
        except Exception as exc:  # noqa: BLE001 - laporkan apa adanya ke user
            errors.append({"title": f.title, "error": str(exc)})
            continue
        if not data:
            errors.append({"title": f.title, "error": "tidak ditemukan di TMDB"})
            continue
        metas.append(data)

    if len(metas) < 2:
        raise HTTPException(
            status_code=400,
            detail={"message": "butuh minimal 2 film valid untuk perbandingan", "errors": errors},
        )

    result = model.predict_new_group(metas, coef)
    keep = ("budget", "revenue", "runtime", "vote_avg", "vote_cnt", "roi")
    return {
        "films": [
            {
                "film": r["film"],
                "year": r["year"],
                "prob": round(r["prob"], 4),
                "rank": i,
                "raw": {
                    k: (round(v, 3) if isinstance(v, (int, float)) else v)
                    for k, v in r["raw"].items() if k in keep
                },
            }
            for i, r in enumerate(result, start=1)
        ],
        "errors": errors,
    }


# ---------------------------------------------------------------- metrik evaluasi
def _grab(pattern: str, text: str, default=None):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


@app.get("/api/metrics")
def metrics():
    """Angka evaluasi LOCO + goodness-of-fit, dibaca dari reports/.

    Frontend memakai ini supaya angka di halaman TIDAK di-hardcode; kalau
    model dilatih ulang dan report diperbarui, halaman otomatis ikut.
    """
    data: dict = {"source": "reports/09_loco.txt (out-of-sample), reports/05_train_meta.txt"}
    if os.path.exists(LOCO):
        txt = open(LOCO, encoding="utf-8").read()
        data["loco"] = {
            "top1": _grab(r"top-1 accuracy\s*:\s*([\d.]+)%", txt),
            "top3": _grab(r"top-3 hit rate\s*:\s*([\d.]+)%", txt),
            "mrr": _grab(r"MRR\s*:\s*([\d.]+)", txt),
            "mean_rank": _grab(r"mean rank pemenang\s*:\s*([\d.]+)", txt),
            "logloss": _grab(r"log loss\s*:\s*([\d.]+)", txt),
            "baseline_budget": _grab(r"budget terbesar\s*:\s*([\d.]+)%", txt),
            "baseline_vote": _grab(r"vote_count terbesar\s*:\s*([\d.]+)%", txt),
        }
    if os.path.exists(TRAIN_META):
        txt = open(TRAIN_META, encoding="utf-8").read()
        data["fit"] = {
            "pseudo_r2": _grab(r"McFadden pseudo-R2\s*:\s*([\d.]+)", txt),
            "concordance": _grab(r"concordance:\s*([\d.]+)", txt),
        }
    return data


# static: gambar & aset halaman. Harus dipasang TERAKHIR supaya /api tidak tertutup.
app.mount("/static", StaticFiles(directory=STATIC), name="static")
