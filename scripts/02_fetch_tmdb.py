#!/usr/bin/env python3
"""Tahap 2 - Ambil metadata film dari TMDB memakai IMDb id (FilmId).

Jauh lebih andal daripada title search: setiap baris Best Picture di full_data.csv
sudah punya IMDb id, jadi kita pakai endpoint /find/{imdb_id} untuk dapat tmdb_id,
lalu /movie/{tmdb_id} untuk fitur lengkap. Simpan skor_match + flag gagal
supaya tahap 3 (validasi manual) fokus ke baris yang perlu dicek.

Input : data/raw/full_data.csv          (Kaggle, tab-separated)
        TMDB_API_KEY                    (di .env atau environment)
Output: data/data_meta.csv              (ceremony, film, imdb_id, tmdb_id, skor_match,
                                          fitur..., flag_gagal)
        reports/02_tmdb_report.txt

Dipakai endpoint v3, api_key sebagai query param. Jeda antar request supaya
tidak kena rate limit. Aman di-resume: film yang sudah ada di output dilewati.
"""
import csv
import io
import os
import sys
import time
import urllib.parse
import urllib.request
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "full_data.csv")
OUT = os.path.join(ROOT, "data", "data_meta.csv")
REPORT = os.path.join(ROOT, "reports", "02_tmdb_report.txt")
API = "https://api.themoviedb.org/3"
SLEEP = 0.26  # ~4 req/detik, aman untuk limit TMDB

FIELDS = [
    "ceremony", "film", "year_film", "imdb_id", "tmdb_id", "skor_match",
    "budget", "revenue", "runtime", "vote_average", "vote_count", "popularity",
    "release_date", "original_language", "genres", "genre_count",
    "production_companies", "production_countries", "flag_gagal",
]


def load_key():
    key = os.environ.get("TMDB_API_KEY", "").strip()
    if key:
        return key
    env = os.path.join(ROOT, ".env")
    if os.path.exists(env):
        for line in open(env, encoding="utf-8"):
            line = line.strip()
            if line.startswith("TMDB_API_KEY"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("TMDB_API_KEY tidak ditemukan (isi .env atau export TMDB_API_KEY).")


def get(path, key, **params):
    params["api_key"] = key
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate limited
                time.sleep(2 * (attempt + 1))
                continue
            if e.code == 404:
                return None
            raise
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"gagal request: {url}")


def read_best_picture():
    txt = open(RAW, encoding="utf-8").read()
    rd = csv.DictReader(io.StringIO(txt), delimiter="\t")
    out = []
    for r in rd:
        if r["CanonicalCategory"].strip() != "BEST PICTURE":
            continue
        imdb = r["FilmId"].strip()
        out.append({
            "ceremony": int(r["Ceremony"]),
            "film": r["Film"].strip(),
            # year_film: kolom Year seperti "1927/28" -> ambil tahun pertama
            "year_film": int(r["Year"].split("/")[0]),
            "imdb_id": imdb,
        })
    # dedupe by (ceremony, film) menjaga satu baris per nomine
    seen = set()
    uniq = []
    for r in out:
        k = (r["ceremony"], r["film"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    return uniq


def load_done():
    if not os.path.exists(OUT):
        return set()
    with open(OUT, encoding="utf-8") as f:
        return {(int(r["ceremony"]), r["film"]) for r in csv.DictReader(f)}


def _cand_year(cand):
    rd = (cand.get("release_date") or "").strip()
    if rd[:4].isdigit():
        return int(rd[:4])
    y = cand.get("year")
    return int(y) if y else 0


def match_score(cand, want_title, want_year):
    """Heuristik skor 0..1: exact title (+0.5), tahun sama (+0.5), selisih <=1 (+0.3)."""
    s = 0.0
    t = (cand.get("title") or "").strip().lower()
    if t == want_title.strip().lower():
        s += 0.5
    elif want_title.strip().lower() in t:
        s += 0.3
    y = _cand_year(cand)
    if y:
        d = y - want_year
        if d == 0:
            s += 0.5
        elif abs(d) <= 1:
            s += 0.3
    return round(min(s, 1.0), 2)


def main():
    key = load_key()
    films = read_best_picture()
    done = load_done()
    todo = [f for f in films if (f["ceremony"], f["film"]) not in done]
    print(f"total film: {len(films)} | sudah ada: {len(done)} | dikerjakan: {len(todo)}")

    new_file = not os.path.exists(OUT)
    fout = open(OUT, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fout, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    stats = {"ok": 0, "gagal": 0}
    for i, f in enumerate(todo, 1):
        row = {k: "" for k in FIELDS}
        row.update({k: f[k] for k in ["ceremony", "film", "year_film", "imdb_id"]})
        found = get(f"/find/{f['imdb_id']}", key, external_source="imdb_id")
        time.sleep(SLEEP)
        cand = None
        if found and found.get("movie_results"):
            cand = found["movie_results"][0]
        if not cand:
            row["flag_gagal"] = "tidak_ditemukan"
            stats["gagal"] += 1
        else:
            tmdb_id = cand["id"]
            row["tmdb_id"] = tmdb_id
            row["skor_match"] = match_score(cand, f["film"], f["year_film"])
            detail = get(f"/movie/{tmdb_id}", key)
            time.sleep(SLEEP)
            if detail:
                genre_names = [g["name"] for g in detail.get("genres", [])]
                comps = [c["name"] for c in detail.get("production_companies", [])][:5]
                ctrys = [c["iso_3166_1"] for c in detail.get("production_countries", [])]
                row.update({
                    "budget": detail.get("budget", 0),
                    "revenue": detail.get("revenue", 0),
                    "runtime": detail.get("runtime") or "",
                    "vote_average": detail.get("vote_average", ""),
                    "vote_count": detail.get("vote_count", ""),
                    "popularity": detail.get("popularity", ""),
                    "release_date": detail.get("release_date", ""),
                    "original_language": detail.get("original_language", ""),
                    "genres": "|".join(genre_names),
                    "genre_count": len(genre_names),
                    "production_companies": "|".join(comps),
                    "production_countries": "|".join(ctrys),
                })
                reject = (float(detail.get("popularity") or 0) < 0.5
                          and int(detail.get("vote_count") or 0) < 10)
                if row["skor_match"] < 0.5:
                    row["flag_gagal"] = "skor_rendah"
                elif reject:
                    row["flag_gagal"] = "kandidat_lemah"
                else:
                    stats["ok"] += 1
            else:
                row["flag_gagal"] = "detail_kosong"
                stats["gagal"] += 1
        writer.writerow(row)
        fout.flush()
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} (ok={stats['ok']} gagal={stats['gagal']})")
    fout.close()

    # laporan coverage per dekade
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    from collections import defaultdict
    dec = defaultdict(lambda: {"n": 0, "ok": 0})
    for r in rows:
        d = (int(r["year_film"]) // 10) * 10
        dec[d]["n"] += 1
        if not r["flag_gagal"]:
            dec[d]["ok"] += 1
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    lines = ["# Laporan tahap 2 - metadata TMDB", f"total film: {len(rows)}", ""]
    lines.append("coverage per dekade:")
    for d in sorted(dec):
        v = dec[d]
        pct = 100 * v["ok"] / v["n"] if v["n"] else 0
        lines.append(f"  {d}s: {v['ok']}/{v['n']} ({pct:.0f}%)")
    gagal = [r for r in rows if r["flag_gagal"]]
    lines += ["", f"perlu cek manual: {len(gagal)}"]
    for r in gagal[:50]:
        lines.append(f"  cer{r['ceremony']:>3} {r['year_film']} {r['film']} -> {r['flag_gagal']}")
    rep = "\n".join(lines) + "\n"
    open(REPORT, "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
