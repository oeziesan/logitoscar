#!/usr/bin/env python3
"""Tahap 7 (varian) - Evaluasi FORWARD CHAINING / rolling origin.

Beda dengan temporal split tunggal (scripts/07_evaluate.py):
  - garis potong digeser maju berkali-kali.
  - di tiap titik origin O: model dilatih di SEMUA ceremony <= O, lalu diuji
    pada jendela ceremony O+1 .. O+STEP (block di depan, belum pernah dilihat).
  - tiap titik di-refit lewat R (scripts/05_train.R) sehingga koefisien
    mencerminkan data yang tersedia saat itu. Tidak ada masa depan di train.

Kenapa lebih jujur daripada satu temporal split: setiap prediksi hanya memakai
data masa lalu, persis kondisi nyata. Lebih banyak titik uji -> angka lebih stabil.

Metrik: top-1, top-3, mean prob/rank pemenang, dibanding baseline budget &
vote_count dalam grup yang sama. Semua ceremony prediksi digabung lalu dihitung
gabungan (micro) per titik, plus rata-rata tertimbang.

Config (env, opsional):
  FC_MIN_ORIGIN  = ceremony minimum untuk origin pertama (default 50)
  FC_STEP        = lebar jendela uji per langkah (default 10)
  FC_EXCLUDE_LAST= jumlah ceremony terakhir yang dikeluarkan dari uji (default 1,
                   karena pemenangnya belum resmi diumumkan)

Output: reports/07_forward_chain.txt, reports/fc_points.csv (per titik)
"""
import csv
import math
import os
import subprocess
import tempfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "data", "data_train.csv")
REPORT = os.path.join(ROOT, "reports", "07_forward_chain.txt")
POINTS = os.path.join(ROOT, "reports", "fc_points.csv")

MIN_ORIGIN = int(os.environ.get("FC_MIN_ORIGIN", 50))
STEP = int(os.environ.get("FC_STEP", 10))
EXCLUDE_LAST = int(os.environ.get("FC_EXCLUDE_LAST", 1))


def load_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def load_coef(path):
    coef = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        t = r["term"].strip()
        if t.startswith("strata") or t == "(Intercept)" or " strata(" in t:
            continue
        coef[t] = float(r["estimate"])
    return coef


def score_group(films, coef):
    s = [sum(coef[k] * float(f[k]) for k in coef if k in f and f[k] not in ("", None))
         for f in films]
    m = max(s)
    e = [math.exp(x - m) for x in s]
    t = sum(e)
    return [x / t for x in e]


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fit_subset(rows):
    """Refit clogit lewat R pada subset rows; return koefisien atau None."""
    td = tempfile.mkdtemp()
    tfile = os.path.join(td, "train.csv")
    write_rows(tfile, rows)
    env = dict(os.environ,
               LOGITOSCAR_TRAIN=tfile,
               LOGITOSCAR_COEF=os.path.join(td, "coef.csv"),
               LOGITOSCAR_META=os.path.join(td, "meta.txt"))
    r = subprocess.run(["Rscript", os.path.join(ROOT, "scripts", "05_train.R")],
                       env=env, capture_output=True, text=True)
    cp = os.path.join(td, "coef.csv")
    if r.returncode == 0 and os.path.exists(cp):
        return load_coef(cp)
    return None


def eval_window(groups, cers, coef):
    n = top1 = top3 = b_budget = b_vote = 0
    prob_sum = rank_sum = 0.0
    for c in cers:
        films = groups[c]
        if not any(int(f["winner"]) == 1 for f in films):
            continue
        probs = score_group(films, coef)
        wi = next(i for i, f in enumerate(films) if int(f["winner"]) == 1)
        order = sorted(range(len(films)), key=lambda i: probs[i], reverse=True)
        rank = order.index(wi) + 1
        n += 1
        top1 += rank == 1
        top3 += rank <= 3
        prob_sum += probs[wi]
        rank_sum += rank
        bb = max(range(len(films)), key=lambda i: float(films[i]["budget_m"]))
        bv = max(range(len(films)), key=lambda i: float(films[i]["vote_cnt_log"]))
        b_budget += bb == wi
        b_vote += bv == wi
    if n == 0:
        return None
    return dict(n=n, top1=100 * top1 / n, top3=100 * top3 / n,
                mean_prob=prob_sum / n, mean_rank=rank_sum / n,
                base_budget=100 * b_budget / n, base_vote=100 * b_vote / n)


def main():
    rows = load_rows(TRAIN)
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["ceremony"])].append(r)
    all_cers = sorted(groups)
    usable = all_cers[:-EXCLUDE_LAST] if EXCLUDE_LAST else all_cers

    points = []
    origin = MIN_ORIGIN
    while origin < usable[-1]:
        train_cers = [c for c in usable if c <= origin]
        test_cers = [c for c in usable if origin < c <= origin + STEP]
        if not test_cers:
            origin += STEP
            continue
        train_rows = [r for c in train_cers for r in groups[c]]
        coef = fit_subset(train_rows)
        if coef is None:
            points.append(dict(origin=origin, n_train=len(train_rows), n_test=0,
                               top1="", top3="", mean_prob="", mean_rank="",
                               base_budget="", base_vote="", note="refit gagal"))
        else:
            res = eval_window(groups, test_cers, coef)
            if res:
                points.append(dict(origin=origin, n_train=len(train_rows), n_test=res["n"],
                                   top1=round(res["top1"], 1), top3=round(res["top3"], 1),
                                   mean_prob=round(res["mean_prob"], 4), mean_rank=round(res["mean_rank"], 2),
                                   base_budget=round(res["base_budget"], 1),
                                   base_vote=round(res["base_vote"], 1), note="ok"))
        print(f"origin {origin}: train={len(train_rows)} test={test_cers[0]}-{test_cers[-1]}")
        origin += STEP

    # agregat tertimbang (berdasarkan n_test)
    ok = [p for p in points if p["note"] == "ok" and p["n_test"]]
    tot_n = sum(p["n_test"] for p in ok)
    def wavg(key):
        return sum(float(p[key]) * p["n_test"] for p in ok) / tot_n
    agg = dict(n_points=len(ok), n_test=tot_n,
               top1=wavg("top1"), top3=wavg("top3"),
               mean_prob=wavg("mean_prob"), mean_rank=wavg("mean_rank"),
               base_budget=wavg("base_budget"), base_vote=wavg("base_vote"))

    # tulis tabel per titik
    with open(POINTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["origin", "n_train", "n_test", "top1", "top3",
                                          "mean_prob", "mean_rank", "base_budget", "base_vote", "note"])
        w.writeheader()
        w.writerows(points)

    lines = [
        "# Laporan evaluasi FORWARD CHAINING (rolling origin)",
        "",
        f"Min origin: {MIN_ORIGIN} | step: {STEP} | ceremony terakhir dibuang dari uji: {EXCLUDE_LAST}",
        "Di tiap titik: train semua ceremony <= origin, uji origin+1..origin+step.",
        "",
        f"## Agregat ({agg['n_points']} titik, {agg['n_test']} ceremony diuji, tertimbang)",
        f"  top-1 (%)        : {agg['top1']:.1f}",
        f"  top-3 (%)        : {agg['top3']:.1f}",
        f"  mean prob winner : {agg['mean_prob']:.4f}",
        f"  mean rank winner : {agg['mean_rank']:.2f}",
        "",
        "## Baseline (agregat tertimbang)",
        f"  budget terbesar top-1     : {agg['base_budget']:.1f}%",
        f"  vote_count terbesar top-1 : {agg['base_vote']:.1f}%",
        "",
        "## Detail per titik",
    ]
    for p in points:
        lines.append("  " + ", ".join(f"{k}={v}" for k, v in p.items()))
    rep = "\n".join(lines) + "\n"
    open(REPORT, "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
