#!/usr/bin/env python3
"""CLI untuk menguji model dari terminal (tanpa web app).

Perintah:
  python cli.py health                 cek model & data & key TMDB
  python cli.py list                   daftar 98 ceremony + pemenang
  python cli.py replay <ceremony>      peluang semua nomine ceremony lampau
  python cli.py predict "A (2023)" "B (2023)" ...
                                       prediksi grup baru via TMDB live
  python cli.py predict "tt15398776:Oppenheimer (2023)" ...
                                       opsional: pakai IMDb id untuk match akurat

Contoh:
  python cli.py replay 82              # 2009, The Hurt Locker menang di peringkat 6
  python cli.py replay 96              # 2023, Oppenheimer menang di peringkat 1
  python cli.py predict "Oppenheimer (2023)" "Barbie (2023)" "Poor Things (2023)"

Butuh TMDB_API_KEY di .env hanya untuk perintah `predict`.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "app"))
sys.path.insert(0, HERE)

import model  # noqa: E402


def cmd_health():
    ok = True
    print("== health ==")
    if os.path.exists(model.COEF):
        coef = model.load_coef()
        print(f"coef.csv      : OK, {len(coef)} fitur")
        print("fitur         :", ", ".join(sorted(coef)))
    else:
        print("coef.csv      : TIDAK ADA (jalankan scripts/05_train.R)")
        ok = False
    if os.path.exists(model.TRAIN):
        rows = model.load_train()
        cers = sorted(set(int(r["ceremony"]) for r in rows))
        print(f"data_train.csv: OK, {len(rows)} film, {len(cers)} ceremony")
    else:
        print("data_train.csv: TIDAK ADA")
        ok = False
    try:
        import tmdb
        tmdb.load_key()
        print("TMDB key      : OK (predict live tersedia)")
    except Exception as e:
        print("TMDB key      : TIDAK ADA ->", e)
        print("               (mode replay tetap jalan, predict live tidak)")
    print("== status:", "SIAP" if ok else "BELUM SIAP", "==")
    return 0 if ok else 1


def cmd_list():
    rows = model.load_train()
    g = model.groups(rows)
    print("ceremony  year   n_nomine  winner")
    for c in sorted(g):
        films = g[c]
        w = [f["film"] for f in films if int(f["winner"]) == 1]
        wy = films[0]["year_film"]
        wtxt = w[0] if w else "(belum diumumkan)"
        print(f"  {c:>3}     {wy}   {len(films):>3}       {wtxt}")
    return 0


def _bar(p, width=30):
    n = int(round(p * width))
    return "#" * n + "-" * (width - n)


def cmd_replay(cer):
    coef = model.load_coef()
    try:
        res = model.replay_group(int(cer), coef)
    except KeyError as e:
        print(e)
        return 1
    future = int(cer) >= 99  # ceremony 99 belum diumumkan; 1-98 resmi
    print(f"== Replay ceremony {cer}" + ("  (nominasi belum diumumkan, label 'winner' bukan ground truth)" if future else "") + " ==")
    for i, r in enumerate(res, 1):
        if future:
            tag = "  <== ditandai menang di data (belum resmi)" if r["winner"] == 1 else ""
        else:
            tag = "  <== PEMENANG" if r["winner"] == 1 else ""
        print(f"{i}. {r['prob']*100:5.1f}% {_bar(r['prob'])}  {r['film']} ({r['year_film']}){tag}")
    return 0


def _parse_film(spec):
    """'Judul (1999)' -> (title, year, imdb_id=None)."""
    m = re.match(r"^(.*)\s*\((\d{4})\)\s*$", spec.strip())
    if m:
        return m.group(1).strip(), int(m.group(2)), None
    return spec.strip(), None, None


def cmd_predict(specs):
    import tmdb
    coef = model.load_coef()
    metas = []
    for spec in specs:
        # dukung format 'tt123:Judul (1999)'
        imdb_id = None
        if ":" in spec and spec.split(":", 1)[0].startswith("tt"):
            imdb_id, spec = spec.split(":", 1)
        title, year, _ = _parse_film(spec)
        print(f"  fetch: {title} ({year}) ...")
        try:
            d = tmdb.resolve(title, year, imdb_id=imdb_id)
        except Exception as e:
            print(f"    GAGAL fetch: {e}")
            continue
        if not d:
            print(f"    TIDAK KETEMU di TMDB, dilewati")
            continue
        print(f"    -> {d['title']} ({d['release_date']}), tmdb_id={d['tmdb_id']}")
        metas.append(d)
    if len(metas) < 2:
        print("butuh minimal 2 film valid untuk perbandingan kelompok")
        return 1
    res = model.predict_new_group(metas, coef)
    print("\n== Prediksi grup baru (z-score per grup kandidat) ==")
    for i, r in enumerate(res, 1):
        print(f"{i}. {r['prob']*100:5.1f}% {_bar(r['prob'])}  {r['film']} ({r['year']})")
    print("\nfitur mentah (transparan):")
    for r in res:
        raw = r["raw"]
        print(f"  {r['film']}: budget={raw.get('budget')} revenue={raw.get('revenue')} "
              f"runtime={raw.get('runtime')} vote_avg={raw.get('vote_avg')} "
              f"vote_cnt_log={round(raw.get('vote_cnt') or 0,2)} roi={raw.get('roi')}")
    return 0


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = args[0], args[1:]
    if cmd == "health":
        return cmd_health()
    if cmd == "list":
        return cmd_list()
    if cmd == "replay":
        if not rest:
            print("pakai: python cli.py replay <ceremony>")
            return 1
        return cmd_replay(rest[0])
    if cmd == "predict":
        if not rest:
            print('pakai: python cli.py predict "Judul (Tahun)" "Judul2 (Tahun2)" ...')
            return 1
        return cmd_predict(rest)
    print(f"perintah tak dikenal: {cmd}\n")
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
