#!/usr/bin/env python3
"""Tahap 4 - Rakit data train conditional logit.

Gabung label (data_label.csv) + metadata (data_meta.csv), turunkan fitur, dan
standarisasi DALAM GRUP (per ceremony) supaya bias erosi nilai uang/vote_count
antar dekade tidak ikut 'dibaca' model. Conditional logit memang membandingkan
antar nomine dalam satu strata, jadi z-score per grup adalah skala yang paling
konsisten.

Aturan:
- Fitur numerik mentah: budget, revenue, runtime, vote_average, popularity.
  budget/revenue = 0 diperlakukan sebagai MISSING (bukan nilai asli), diimputasi
  dengan median grup.
- Turunan: budget_m (juta), revenue_m, ROI = revenue/budget (hanya bila budget>0),
  log1p(vote_count) untuk meredam rentang, is_english, jumlah_genre.
- vote_count dipakai dalam bentuk log, karena rentangnya ~50 -> 9000 antar era.
- Setelah semua mentah, tiap fitur numerik di-z-score dalam grup (ceremony).
  Fitur yang konstan dalam grup diberi 0 (tidak informatif untuk comparison).
- is_english, genre one-hot: sudah binary, tetap dipakai sebagai indikator
  dalam grup (dipakai sebagai deviasi dari rata-rata grup juga).
- Kolom strata = ceremony.

Output: data/data_train.csv, data/scaler_info.txt (dokumentasi skala/aturnya).
"""
import csv
import math
import os
import statistics
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL = os.path.join(ROOT, "data", "data_label.csv")
META = os.path.join(ROOT, "data", "data_meta.csv")
OUT = os.path.join(ROOT, "data", "data_train.csv")
INFO = os.path.join(ROOT, "data", "scaler_info.txt")

NUMERIC_RAW = ["budget", "revenue", "runtime", "vote_average", "vote_count", "popularity"]
# genre biner. Animation/Documentary dibuang: terlalu jarang (<=3 film, tiap
# grup cuma 1) -> separasi sempurna dan koefisien infinite di clogit.
TOP_GENRES = ["Drama", "Comedy", "Romance", "Crime", "Thriller", "Action",
              "Adventure", "History", "War", "Western", "Music", "Mystery",
              "Science Fiction", "Family"]
# genre yang muncul, tapi jarang -> digabung ke 'genre_other' bila tidak di TOP_GENRES
EXTRA_DROP = {"Animation", "Documentary"}


def num(x):
    try:
        v = float(str(x).strip())
        return v if not math.isnan(v) else None
    except (TypeError, ValueError):
        return None


def load():
    lab = {(int(r["ceremony"]), r["film"].strip()): r
           for r in csv.DictReader(open(LABEL, encoding="utf-8"))}
    meta = {(int(r["ceremony"]), r["film"].strip()): r
            for r in csv.DictReader(open(META, encoding="utf-8"))}
    rows = []
    for k, l in lab.items():
        m = meta.get(k)
        if not m or m.get("tmdb_id", "") == "":
            continue  # tidak ada metadata -> drop (seharusnya 0 karena coverage ~100%)
        rows.append({**l, **m, "winner": int(l["winner"])})
    return rows


def build_features(rows):
    for r in rows:
        budget = num(r["budget"]) or 0
        revenue = num(r["revenue"]) or 0
        # 0 diperlakukan missing
        r["_budget"] = budget if budget > 0 else None
        r["_revenue"] = revenue if revenue > 0 else None
        r["_runtime"] = num(r["runtime"])
        r["_vote_avg"] = num(r["vote_average"])
        r["_vote_cnt"] = math.log1p(num(r["vote_count"]) or 0)
        r["_popularity"] = num(r["popularity"])
        r["is_english"] = 1 if str(r["original_language"]).strip().lower() == "en" else 0
        r["genre_count"] = num(r["genre_count"]) or 0
        gen = set(g for g in str(r["genres"]).split("|") if g)
        for g in TOP_GENRES:
            r["genre_" + g.replace(" ", "_")] = 1 if g in gen else 0
        r["genre_other"] = 1 if gen - set(TOP_GENRES) else 0
        # ROI dihitung belakangan setelah imputasi budget/revenue


def impute_group(rows, cols):
    """Isi None dengan median grup untuk tiap kolom."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["ceremony"]].append(r)
    for c, films in groups.items():
        for col in cols:
            vals = [f[col] for f in films if f[col] is not None]
            med = statistics.median(vals) if vals else 0.0
            for f in films:
                if f[col] is None:
                    f[col] = med


def derive_ratio(rows):
    for r in rows:
        b, rev = r["_budget"], r["_revenue"]
        r["_roi"] = (rev / b) if (b and b > 0) else None


def zscore_in_group(rows, cols):
    """z-score tiap kolom per grup; kolom konstan dalam grup -> 0."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["ceremony"]].append(r)
    for c, films in groups.items():
        for col in cols:
            vals = [f[col] for f in films]
            mean = statistics.fmean(vals)
            sd = statistics.pstdev(vals)
            for f in films:
                f[col + "_z"] = 0.0 if sd == 0 else (f[col] - mean) / sd


def main():
    rows = load()

    # cek prasyarat: satu winner per ceremony (konsistensi akhir)
    g = defaultdict(int)
    for r in rows:
        g[r["ceremony"]] += r["winner"]
    bad = {c: w for c, w in g.items() if w != 1}
    assert not bad, f"grup rusak (winner != 1): {bad}"

    build_features(rows)
    base = ["_budget", "_revenue", "_runtime", "_vote_avg", "_vote_cnt", "_popularity"]
    impute_group(rows, base)
    derive_ratio(rows)
    # roi/missing: derive sebelum impute; impute roi per grup
    impute_group(rows, ["_roi"])

    zcols = base + ["_roi", "is_english", "genre_count"] + \
        ["genre_" + g_.replace(" ", "_") for g_ in TOP_GENRES] + ["genre_other"]
    zscore_in_group(rows, zcols)

    out_cols = (["ceremony", "film", "year_film", "winner"]
                + ["budget_m", "revenue_m", "runtime", "vote_avg", "vote_cnt_log",
                   "popularity", "roi", "is_english", "genre_count"]
                + ["genre_" + g_.replace(" ", "_") for g_ in TOP_GENRES]
                + ["z_budget", "z_revenue", "z_runtime", "z_vote_avg", "z_vote_cnt",
                   "z_popularity", "z_roi", "z_is_english", "z_genre_count"]
                + ["z_genre_" + g_.replace(" ", "_") for g_ in TOP_GENRES]
                + ["z_genre_other"])

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(out_cols)
        for r in rows:
            row = [
                r["ceremony"], r["film"], r["year_film"], r["winner"],
                round(r["_budget"] / 1e6, 2) if r["_budget"] else 0,
                round(r["_revenue"] / 1e6, 2) if r["_revenue"] else 0,
                round(r["_runtime"] or 0, 1),
                round(r["_vote_avg"] or 0, 3),
                round(r["_vote_cnt"], 4),
                round(r["_popularity"] or 0, 3),
                round(r["_roi"] or 0, 3),
                r["is_english"],
                int(r["genre_count"]),
            ]
            row += [r["genre_" + g_.replace(" ", "_")] for g_ in TOP_GENRES]
            row += [round(r[c + "_z"], 4) for c in base]
            row += [round(r["_roi_z"], 4), round(r["is_english_z"], 4), round(r["genre_count_z"], 4)]
            row += [round(r["genre_" + g_.replace(" ", "_") + "_z"], 4) for g_ in TOP_GENRES]
            row += [round(r["genre_other_z"], 4)]
            w.writerow(row)

    # dokumentasi
    lines = [
        "# Dokumentasi skala & aturan fitur (tahap 4)",
        "",
        "Baris = satu film (nomine). Grup = ceremony (strata).",
        "",
        "Mentah (sebelum z-score):",
        "  budget_m, revenue_m : budget/revenue TMDB dalam juta USD. Nilai 0 asli",
        "                        diperlakukan MISSING -> diimputasi median grup.",
        "  runtime             : menit.",
        "  vote_avg            : vote_average TMDB (skala 0-10).",
        "  vote_cnt_log        : log1p(vote_count) untuk meredam rentang lintas era.",
        "  popularity          : popularity TMDB mentah.",
        "  roi                 : revenue/budget (hanya bila budget>0; else median grup).",
        "  is_english, genre_* : indikator biner.",
        "  genre_count         : jumlah genre film.",
        "",
        "Skala model (dipakai training & scoring): SETIAP fitur numerik di-z-score",
        "DALAM GRUP (ceremony). Kolom prefix 'z_'. Kolom konstan dalam grup -> 0.",
        "Ini membuat perbandingan hanya antar nomine pada ceremony yang sama,",
        "menghilangkan tren angka absolut antar dekade (inflasi, jumlah voter).",
        "",
        "Untuk scoring film baru (ceremony belum ada): hitung z-score terhadap",
        "rata-rata & stdev kandidat nomine pada ceremony itu sendiri, pakai",
        "nilai mentah (budget_m, revenue_m, ...), bukan kolom z_ dari train.",
    ]
    open(INFO, "w", encoding="utf-8").write("\n".join(lines) + "\n")

    print(f"baris: {len(rows)} | grup: {len(g)} | kolom: {len(out_cols)}")
    print(f"output: {OUT}")
    print(f"info  : {INFO}")


if __name__ == "__main__":
    main()
