#!/usr/bin/env python3
"""Tahap 7 - Evaluasi choice model.

Split per waktu (bukan random): train tahun <= CUTOFF, test tahun > CUTOFF.
Evaluasi ulang train conditional logit pada subset train lewat R (scripts/05_train.R
dipanggil dengan flag subset), lalu skor test pakai koefisien itu. Kalau R tidak
tersedia, pakai coef.csv penuh (mode --no-refit) dengan catatan keterbatasan.

Metrik:
  1. % ceremony test di mana pemenang asli = top-1 (prob tertinggi)
  2. % ceremony test di mana pemenang ada di top-3
  3. rata-rata probabilitas & rank pemenang
Baseline:
  - budget_m terbesar dalam grup
  - vote_cnt_log terbesar (proxy popularitas luas)
Catatan: "nominasi terbanyak" dikecualikan (leakage informasi hasil).

Ceremony terakhir (nominasi belum diumumkan) dikeluarkan dari test.
"""
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "data", "data_train.csv")
COEF = os.path.join(ROOT, "coef.csv")
REPORT = os.path.join(ROOT, "reports", "07_evaluation.txt")
CUTOFF = 2000          # train <= 2000, test > 2000
EXCLUDE_TEST_LAST = 1  # buang N ceremony terakhir dari test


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
    s = []
    for f in films:
        s.append(sum(coef[k] * float(f[k]) for k in coef if k in f and f[k] not in ("", None)))
    m = max(s)
    e = [math.exp(x - m) for x in s]
    t = sum(e)
    return [x / t for x in e]


def evaluate(rows, coef, label):
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["ceremony"])].append(r)
    # buang N ceremony terakhir (data masa depan)
    cer_ordered = sorted(groups)
    test_cers = cer_ordered[:-EXCLUDE_TEST_LAST] if EXCLUDE_TEST_LAST else cer_ordered
    test_cers = [c for c in test_cers if any(int(r["winner"]) == 1 for r in groups[c])]

    top1 = top3 = 0
    probs_win, ranks_win = [], []
    base_budget = base_vote = 0
    rows_detail = []
    for c in test_cers:
        films = groups[c]
        probs = score_group(films, coef)
        win_idx = next(i for i, f in enumerate(films) if int(f["winner"]) == 1)
        order = sorted(range(len(films)), key=lambda i: probs[i], reverse=True)
        rank = order.index(win_idx) + 1
        top1 += 1 if rank == 1 else 0
        top3 += 1 if rank <= 3 else 0
        probs_win.append(probs[win_idx])
        ranks_win.append(rank)
        # baseline: pilih budget terbesar
        b = max(range(len(films)), key=lambda i: float(films[i]["budget_m"]))
        base_budget += 1 if b == win_idx else 0
        v = max(range(len(films)), key=lambda i: float(films[i]["vote_cnt_log"]))
        base_vote += 1 if v == win_idx else 0
        rows_detail.append((c, films[win_idx]["film"], rank, round(probs[win_idx], 4),
                            films[b]["film"] == films[win_idx]["film"],
                            films[v]["film"] == films[win_idx]["film"]))

    n = len(test_cers)
    res = {
        "label": label,
        "n_test": n,
        "top1": 100 * top1 / n,
        "top3": 100 * top3 / n,
        "mean_prob": sum(probs_win) / n,
        "mean_rank": sum(ranks_win) / n,
        "baseline_budget_top1": 100 * base_budget / n,
        "baseline_vote_top1": 100 * base_vote / n,
    }
    return res, rows_detail


def main():
    rows = load_rows(TRAIN)
    # split
    train = [r for r in rows if int(r["year_film"]) <= CUTOFF]
    test = [r for r in rows if int(r["year_film"]) > CUTOFF]

    messages = []
    # coba refit pada subset train pakai R
    coef_path = COEF
    refit = False
    rscript = subprocess.run(["which", "Rscript"], capture_output=True, text=True)
    if rscript.returncode == 0 and os.path.exists(COEF):
        try:
            tmpdir = tempfile.mkdtemp()
            tfile = os.path.join(tmpdir, "train_subset.csv")
            with open(tfile, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                for r in train:
                    w.writerow(r)
            # pakai skrip R dengan override input/output
            env = dict(os.environ, LOGITOSCAR_TRAIN=tfile, LOGITOSCAR_COEF=os.path.join(tmpdir, "coef.csv"),
                       LOGITOSCAR_META=os.path.join(tmpdir, "meta.txt"))
            r = subprocess.run(["Rscript", os.path.join(ROOT, "scripts", "05_train.R")],
                               env=env, capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(os.path.join(tmpdir, "coef.csv")):
                coef_path = os.path.join(tmpdir, "coef.csv")
                refit = True
                messages.append("koefisien di-refit pada subset train (<= %d)" % CUTOFF)
            else:
                messages.append("refit R gagal, pakai coef.csv penuh: " + r.stderr[-300:])
        except Exception as e:
            messages.append("refit error, pakai coef.csv penuh: %s" % e)
    else:
        messages.append("Rscript tidak ada / coef.csv belum dibuat: pakai coef.csv (mode terbatas)")

    if not os.path.exists(coef_path):
        sys.exit("coef.csv tidak ditemukan, jalankan scripts/05_train.R dulu.")

    coef = load_coef(coef_path)
    res, detail = evaluate(test, coef, "test %d+" % (CUTOFF + 1))

    lines = [
        "# Laporan evaluasi (tahap 7)",
        "",
        "Split: train year <= %d (%d film), test year > %d (%d film). Bukan random split."
        % (CUTOFF, len(train), CUTOFF, len(test)),
        "Ceremony terakhir (nominasi belum diumumkan) dikeluarkan dari test ke-%d." % EXCLUDE_TEST_LAST,
        "Catatan: " + " | ".join(messages),
        "",
        "## Hasil model",
        f"  test ceremony      : {res['n_test']}",
        f"  top-1 winner (%)   : {res['top1']:.1f}",
        f"  top-3 winner (%)   : {res['top3']:.1f}",
        f"  mean prob winner   : {res['mean_prob']:.4f}",
        f"  mean rank winner   : {res['mean_rank']:.2f}",
        "",
        "## Baseline (dalam grup)",
        f"  budget terbesar top-1     : {res['baseline_budget_top1']:.1f}%",
        f"  vote_count terbesar top-1 : {res['baseline_vote_top1']:.1f}%",
        "",
        "## Verdict",
    ]
    beat = res["top1"] > max(res["baseline_budget_top1"], res["baseline_vote_top1"])
    lines.append("  Model %s baseline." % ("MENANG atas" if beat else "TIDAK mengalahkan"))
    lines += ["", "## Detail per ceremony (ceremony, film pemenang, rank, prob, baseline_budget_benar, baseline_vote_benar)"]
    for d in detail:
        lines.append("  %s" % (d,))
    rep = "\n".join(lines) + "\n"
    open(REPORT, "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
