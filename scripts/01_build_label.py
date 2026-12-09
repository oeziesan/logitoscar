#!/usr/bin/env python3
"""Tahap 1 - Rapihin label Best Picture dan validasi prasyarat conditional logit.

Input : data/raw/the_oscar_award.csv  (dari Kaggle, unduh manual)
Output: data/data_label.csv           (ceremony, film, year_film, winner)
        reports/01_label_report.txt   (log validasi)

Prasyarat wajib conditional logit: setiap grup (ceremony) punya TEPAT satu winner.
Skrip gagal (exit 1) kalau prasyarat tidak terpenuhi.
"""
import csv
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "the_oscar_award.csv")
OUT = os.path.join(ROOT, "data", "data_label.csv")
REPORT = os.path.join(ROOT, "reports", "01_label_report.txt")

CATEGORY = "BEST PICTURE"


def is_true(v):
    return str(v).strip().lower() == "true"


def main():
    if not os.path.exists(RAW):
        sys.exit(f"input tidak ditemukan: {RAW}\nunduh dari Kaggle dan taruh di sana.")

    rows = list(csv.DictReader(open(RAW, encoding="utf-8")))
    bp = [r for r in rows if r["canon_category"] == CATEGORY]
    bp = [r for r in bp if r["film"].strip()]  # buang film kosong

    # grup per ceremony
    groups = defaultdict(list)
    for r in bp:
        groups[int(r["ceremony"])].append(r)

    empty_removed = sum(1 for r in rows if r["canon_category"] == CATEGORY and not r["film"].strip())
    bad = {}
    for c, films in groups.items():
        w = sum(1 for f in films if is_true(f["winner"]))
        if w != 1:
            bad[c] = w

    # tulis output
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ceremony", "film", "year_film", "winner"])
        for r in bp:
            w.writerow([
                int(r["ceremony"]),
                r["film"].strip(),
                int(r["year_film"]),
                1 if is_true(r["winner"]) else 0,
            ])

    # laporan
    lines = [
        "# Laporan validasi tahap 1 - label Best Picture",
        f"total baris raw            : {len(rows)}",
        f"baris {CATEGORY}         : {sum(1 for r in rows if r['canon_category'] == CATEGORY)}",
        f"film kosong dibuang        : {empty_removed}",
        f"baris dipakai              : {len(bp)}",
        f"jumlah ceremony            : {len(groups)}",
        f"total winner               : {sum(1 for r in bp if is_true(r['winner']))}",
        f"grup dengan winner != 1    : {len(bad)}",
        "",
    ]
    if bad:
        lines.append("GRUP BERMASALAH:")
        for c in sorted(bad):
            lines.append(f"  ceremony {c}: {bad[c]} winner")
    else:
        lines.append("SEMUA GRUP PUNYA TEPAT SATU WINNER - prasyarat conditional logit terpenuhi.")

    dec = Counter((int(r["year_film"]) // 10) * 10 for r in bp)
    lines.append("")
    lines.append("distribusi film per dekade:")
    for d in sorted(dec):
        lines.append(f"  {d}s: {dec[d]}")

    report = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    open(REPORT, "w", encoding="utf-8").write(report)
    print(report)

    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
