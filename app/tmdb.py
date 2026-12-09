"""TMDB fetch untuk Mode B. Reuse logika tahap 2 (find by imdb, search by title)."""
import json
import os
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://api.themoviedb.org/3"
SLEEP = 0.26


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
    raise RuntimeError("TMDB_API_KEY tidak ditemukan (.env atau env).")


def _get(path, key, **params):
    params["api_key"] = key
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            if e.code == 404:
                return None
            raise
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"gagal request: {url}")


def find_by_imdb(imdb_id, key):
    r = _get(f"/find/{imdb_id}", key, external_source="imdb_id")
    time.sleep(SLEEP)
    if r and r.get("movie_results"):
        return r["movie_results"][0]["id"]
    return None


def search_movie(title, year, key):
    params = {"query": title}
    if year:
        params["year"] = year
    r = _get("/search/movie", key, **params)
    time.sleep(SLEEP)
    if r and r.get("results"):
        # pilih yang tahunnya paling dekat bila ada
        best = None
        for c in r["results"][:5]:
            rd = (c.get("release_date") or "")[:4]
            dy = abs(int(rd) - int(year)) if rd.isdigit() and year else 99
            if best is None or dy < best[0]:
                best = (dy, c["id"])
        return best[1]
    return None


def detail(tmdb_id, key):
    d = _get(f"/movie/{tmdb_id}", key)
    time.sleep(SLEEP)
    if not d:
        return None
    genres = [g["name"] for g in d.get("genres", [])]
    return {
        "tmdb_id": d.get("id"),
        "title": d.get("title"),
        "original_title": d.get("original_title"),
        "release_date": d.get("release_date"),
        "year": int(d["release_date"][:4]) if (d.get("release_date") or "")[:4].isdigit() else None,
        "budget": d.get("budget", 0),
        "revenue": d.get("revenue", 0),
        "runtime": d.get("runtime"),
        "vote_average": d.get("vote_average"),
        "vote_count": d.get("vote_count"),
        "popularity": d.get("popularity"),
        "original_language": d.get("original_language"),
        "genres": genres,
        "genre_count": len(genres),
    }


def resolve(title, year=None, imdb_id=None, key=None):
    key = key or load_key()
    tid = None
    if imdb_id:
        tid = find_by_imdb(imdb_id, key)
    if tid is None:
        tid = search_movie(title, year, key)
    if tid is None:
        return None
    return detail(tid, key)
