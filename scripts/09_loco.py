#!/usr/bin/env python3
"""Leave-one-ceremony-out (LOCO) - evaluasi TANPA menghapal.

Untuk tiap ceremony k: model dilatih di SEMUA ceremony KECUALI k, lalu diuji
di ceremony k. Tidak ada satu pun film ceremony test yang dilihat model saat
latih. Ini metrik out-of-sample yang jujur untuk seluruh 1-98.

Untuk tiap fold: refit via R (scripts/05_train.R) pada subset, lalu skor.
Hasil per ceremony + agregat + per dekade, plus baseline dalam grup.

Ceremony 98 (winner belum resmi) dilaporkan terpisah, tidak masuk agregat.
Env:
  LOCO_EXCLUDE_LAST=1 (default) buang N ceremony terakhir dari agregat resmi
Output: reports/09_loco.txt, reports/09_loco_detail.csv
"""
import csv
import math
import os
import subprocess
import tempfile
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(ROOT, "data", "data_train.csv")
REPORT = os.path.join(ROOT, "reports", "09_loco.txt")
DETAIL = os.path.join(ROOT, "reports", "09_loco_detail.csv")
EXCLUDE_LAST = int(os.environ.get("LOCO_EXCLUDE_LAST", 1))


def load_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))


def load_coef(path):
    coef = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        t = r["term"].strip()
        if t.startswith("strata") or t == "(Intercept)":
            continue
        coef[t] = float(r["estimate"])
    return coef


def softmax(s):
    m = max(s)
    e = [math.exp(x - m) for x in s]
    t = sum(e)
    return [x / t for x in e]


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fit_subset(rows):
    td = tempfile.mkdtemp()
    tf = os.path.join(td, "train.csv")
    write_rows(tf, rows)
    env = dict(os.environ, LOGITOSCAR_TRAIN=tf,
               LOGITOSCAR_COEF=os.path.join(td, "coef.csv"),
               LOGITOSCAR_META=os.path.join(td, "meta.txt"))
    r = subprocess.run(["Rscript", os.path.join(ROOT, "scripts", "05_train.R")],
                       env=env, capture_output=True, text=True)
    cp = os.path.join(td, "coef.csv")
    if r.returncode == 0 and os.path.exists(cp):
        return load_coef(cp)
    return None


def main():
    rows = load_rows(TRAIN)
    groups = defaultdict(list)
    for r in rows:
        groups[int(r["ceremony"])].append(r)
    cers = sorted(groups)
    official_last = cers[-EXCLUDE_LAST - 1] if EXCLUDE_LAST else cers[-1]

    detail = []
    for i, c in enumerate(cers, 1):
        train_rows = [r for cc in cers if cc != c for r in groups[cc]]
        coef = fit_subset(train_rows)
        if coef is None:
            print(f"[{i}/{len(cers)}] cer {c}: refit GAGAL")
            continue
        films = groups[c]
        scores = [sum(coef[k] * float(f[k]) for k in coef if k in f and f[k] not in ("", None))
                  for f in films]
        probs = softmax(scores)
        wi = next(j for j, f in enumerate(films) if int(f["winner"]) == 1)
        order = sorted(range(len(films)), key=lambda j: probs[j], reverse=True)
        rank = order.index(wi) + 1
        pwin = probs[wi]
        bb = max(range(len(films)), key=lambda j: float(films[j]["budget_m"]))
        bv = max(range(len(films)), key=lambda j: float(films[j]["vote_cnt_log"]))
        future = 1 if c > official_last else 0
        detail.append(dict(ceremony=c, year_film=int(films[wi]["year_film"]),
                           n_nomine=len(films), winner=films[wi]["film"], rank=rank,
                           prob_winner=round(pwin, 4), mrr=round(1.0 / rank, 4),
                           logloss=round(-math.log(max(pwin, 1e-12)), 4),
                           top1=1 if rank == 1 else 0, top3=1 if rank <= 3 else 0,
                           top1_random=round(1.0 / len(films), 4),
                           base_budget_ok=1 if bb == wi else 0,
                           base_vote_ok=1 if bv == wi else 0, future=future,
                           n_train_films=len(train_rows)))
        print(f"[{i}/{len(cers)}] cer {c}: rank={rank} prob={pwin:.3f} "
              f"top{'1' if rank==1 else ('3' if rank<=3 else 'X')} "
              f"(train {len(train_rows)} film)")

    off = [d for d in detail if d["future"] == 0]

    def agg(ds):
        m = len(ds)
        return dict(n=m,
                    top1=sum(d["top1"] for d in ds) / m,
                    top3=sum(d["top3"] for d in ds) / m,
                    mrr=sum(d["mrr"] for d in ds) / m,
                    mean_rank=sum(d["rank"] for d in ds) / m,
                    mean_prob=sum(d["prob_winner"] for d in ds) / m,
                    logloss=sum(d["logloss"] for d in ds) / m,
                    rand=sum(d["top1_random"] for d in ds) / m,
                    base_budget=sum(d["base_budget_ok"] for d in ds) / m,
                    base_vote=sum(d["base_vote_ok"] for d in ds) / m)

    A = agg(off)
    by_dec = defaultdict(list)
    for d in off:
        by_dec[(d["year_film"] // 10) * 10].append(d)

    lines = [
        "# Leave-one-ceremony-out (LOCO) - evaluasi out-of-sample jujur",
        "",
        f"Tiap ceremony diuji pakai model yang TIDAK pernah melihat filmnya.",
        (f"Agregat resmi: {A['n']} ceremony." if not EXCLUDE_LAST
         else f"Agregat resmi: {A['n']} ceremony (cer terakhir dipisah, winner belum resmi)."),
        "",
        "## Metrik (out-of-sample)",
        f"  top-1 accuracy      : {A['top1']*100:.1f}%  (acak: {A['rand']*100:.1f}%)",
        f"  top-3 hit rate      : {A['top3']*100:.1f}%",
        f"  MRR                 : {A['mrr']:.3f}",
        f"  mean rank pemenang  : {A['mean_rank']:.2f}",
        f"  mean prob pemenang  : {A['mean_prob']:.3f}",
        f"  log loss            : {A['logloss']:.3f}",
        "",
        "## Baseline",
        f"  budget terbesar     : {A['base_budget']*100:.1f}%",
        f"  vote_count terbesar : {A['base_vote']*100:.1f}%",
        "",
        "## Per dekade (out-of-sample)",
        "  dekade  n  top1%  top3%  MRR   mean_rank",
    ]
    for d in sorted(by_dec):
        a = agg(by_dec[d])
        lines.append(f"  {d}s  {a['n']:3}  {a['top1']*100:5.1f}  {a['top3']*100:5.1f}  {a['mrr']:.3f}  {a['mean_rank']:.2f}")

    fut = [d for d in detail if d["future"] == 1]
    for f in fut:
        lines += ["", f"## Ceremony {f['ceremony']} (winner belum resmi, di luar agregat)",
                  f"  ditandai: {f['winner']} | rank={f['rank']} prob={f['prob_winner']}"]

    rep = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w", encoding="utf-8").write(rep)
    with open(DETAIL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader()
        w.writerows(detail)
    print("\n" + rep)
    print(f"detail -> {DETAIL}")


if __name__ == "__main__":
    main()
