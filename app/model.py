"""Inti model: muat koefisien, bangun fitur, hitung peluang softmax per grup.

Dipakai oleh CLI (`cli.py`) dan web app (`app/main.py`). Modul ini tidak
mengubah pipeline training - ia hanya MEMBACA:

    coef.csv             koefisien conditional logit hasil scripts/05_train.R
    data/data_train.csv  fitur per film (kolom z_ sudah di-z-score per grup)

Ada dua jalur hitung:

    replay_group(ceremony)
        Grup lama. Kolom ``z_*`` di data_train.csv sudah di-z-score per grup saat
        training, jadi dipakai APA ADANYA - jangan di-rescale lagi.

    predict_new_group(metas)
        Grup baru (mis. dari TMDB). Fitur mentah dibangun dulu, lalu di-z-score
        DI DALAM grup kandidat itu sendiri (perbandingan antar nomine yang sama),
        bukan memakai mean/std training. Fitur yang dipakai = persis daftar
        ``term`` di coef.csv.

Rumus peluang (conditional logit, tanpa intercept):

    score_i = sum_k coef_k * x_{i,k}
    P_i     = exp(score_i) / sum_j exp(score_j)   # softmax dalam satu grup

Contoh pemakaian:

    import model
    coef = model.load_coef()
    hasil = model.replay_group(82, coef)      # list film + peluang, urut teratas
"""
import csv
import math
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COEF = os.path.join(ROOT, "coef.csv")
TRAIN = os.path.join(ROOT, "data", "data_train.csv")
META = os.path.join(ROOT, "data", "data_meta.csv")

# genre yang dipakai model (harus sinkron dgn TOP_GENRES tahap 4)
GENRES = ["Drama", "Comedy", "Romance", "Crime", "Thriller", "Action",
          "Adventure", "History", "War", "Western", "Music", "Mystery",
          "Science Fiction", "Family"]


def load_coef(path=COEF):
    coef = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = r["term"].strip().strip('"')
            if t.startswith("strata") or t == "(Intercept)":
                continue
            coef[t] = float(r["estimate"])
    return coef


def softmax(scores):
    m = max(scores)
    e = [math.exp(s - m) for s in scores]
    t = sum(e)
    return [x / t for x in e]


def linear_score(features, coef):
    """features: dict nama->nilai, pakai hanya term yang ada di coef."""
    s = 0.0
    for k, b in coef.items():
        v = features.get(k)
        if v is None or v == "":
            continue
        s += b * float(v)
    return s


# ---------- Mode A: replay grup lama ----------

def load_train():
    return list(csv.DictReader(open(TRAIN, encoding="utf-8")))


def groups(rows):
    g = {}
    for r in rows:
        g.setdefault(int(r["ceremony"]), []).append(r)
    return g


def replay_group(ceremony, coef, rows=None):
    rows = rows or load_train()
    g = groups(rows)
    if ceremony not in g:
        raise KeyError(f"ceremony {ceremony} tidak ada")
    films = g[ceremony]
    # fitur sudah dalam bentuk z_ per grup; langsung skor
    scores = [linear_score({k: f[k] for k in coef}, coef) for f in films]
    probs = softmax(scores)
    out = []
    for f, p, s in zip(films, probs, scores):
        out.append({
            "film": f["film"],
            "year_film": int(f["year_film"]),
            "prob": p,
            "score": s,
            "winner": int(f["winner"]),
        })
    out.sort(key=lambda x: x["prob"], reverse=True)
    return out


# ---------- Mode B: prediksi grup baru ----------

def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def build_raw_features(meta):
    """meta: dict turunan TMDB (budget, revenue, runtime, vote_average,
    vote_count, popularity, genres(list), original_language, genre_count)."""
    budget = meta.get("budget") or 0
    revenue = meta.get("revenue") or 0
    feats = {
        "budget": budget if budget > 0 else None,
        "revenue": revenue if revenue > 0 else None,
        "runtime": _num(meta.get("runtime")),
        "vote_avg": _num(meta.get("vote_average")),
        "vote_cnt": math.log1p(_num(meta.get("vote_count")) or 0),
        "popularity": _num(meta.get("popularity")),
        "is_english": 1 if str(meta.get("original_language", "")).lower() == "en" else 0,
        "genre_count": _num(meta.get("genre_count")) or len(meta.get("genres", [])),
    }
    genres = set(meta.get("genres", []) or [])
    for gname in GENRES:
        feats["genre_" + gname] = 1 if gname in genres else 0
    feats["roi"] = (revenue / budget) if (budget > 0) else None
    return feats


# map nama fitur mentah -> nama term di coef
RAW_TO_TERM = {
    "budget": "z_budget",
    "revenue": "z_revenue",
    "runtime": "z_runtime",
    "vote_avg": "z_vote_avg",
    "vote_cnt": "z_vote_cnt",
    "popularity": "z_popularity",
    "roi": "z_roi",
    "is_english": "z_is_english",
    "genre_count": "z_genre_count",
    **{"genre_" + g: "z_genre_" + g for g in GENRES},
}


def impute_median_group(raw_feats_list, keys):
    """Isi None dengan median grup per kolom (kandidat itu)."""
    for k in keys:
        vals = [f[k] for f in raw_feats_list if f.get(k) is not None]
        med = statistics.median(vals) if vals else None
        if med is None:
            med = 0.0
        for f in raw_feats_list:
            if f.get(k) is None:
                f[k] = med


def zscore_group(raw_feats_list, keys):
    """z-score tiap kolom dalam grup; konstan -> 0. Return dict term->nilai."""
    zfeats = [{} for _ in raw_feats_list]
    for k in keys:
        vals = [float(f.get(k) or 0.0) for f in raw_feats_list]
        mean = statistics.fmean(vals)
        sd = statistics.pstdev(vals)
        for f, v in zip(zfeats, vals):
            f[RAW_TO_TERM.get(k, k)] = 0.0 if sd == 0 else (v - mean) / sd
    return zfeats


def predict_new_group(metas, coef):
    """metas: list dict fitur TMDB per kandidat. Return list dict peluang."""
    raw = [build_raw_features(m) for m in metas]
    # hanya impute/zscore kolom yang beneran dipakai model (mis. budget/revenue
    # mungkin tidak ada di coef final -> tetap aman)
    impute_keys = [k for k in ["budget", "revenue", "roi"] if k in raw[0]]
    impute_median_group(raw, impute_keys)
    # z-score semua kolom mentah (coef hanya ambil yang dipakai)
    zkeys = [k for k in raw[0].keys()]
    zfeats = zscore_group(raw, zkeys)
    scores = [linear_score(zf, coef) for zf in zfeats]
    probs = softmax(scores)
    out = []
    for m, zf, p, s in zip(metas, zfeats, probs, scores):
        out.append({
            "film": m.get("title") or m.get("film"),
            "year": m.get("year"),
            "prob": p,
            "score": s,
            "raw": raw[metas.index(m)],
        })
    out.sort(key=lambda x: x["prob"], reverse=True)
    return out
