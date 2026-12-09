"""Fetch candidate Best Picture films for a release year from TMDB, then rank.

The idea: before the Academy announces its nominees, rank every 2026 release that
looks like a serious contender. TMDB's discover endpoint gives the list, a set of
honest filters trims it to films a studio would actually campaign, and the existing
model ranks whatever survives.

The filters are a judgment call, not a truth. They are printed in the UI so a reader
can see exactly what was let in and what was left out:

    release year       = the chosen year
    runtime            >= 80 minutes
    vote_count         >= 500           (a film people have actually rated)
    budget and revenue  both > 0        (TMDB often has 0 for small releases)
    genre              not documentary

Nothing here looks at who won. It only sorts films that already exist.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import tmdb

DISCOVER = "https://api.themoviedb.org/3/discover/movie"

# TMDB genre id for Documentary; such films never win Best Picture.
DOCUMENTARY_ID = 99

FILTER_TEXT = [
    "released in the chosen year",
    "runtime at least 80 minutes",
    "at least 500 TMDB votes",
    "budget and revenue both reported",
    "not a documentary",
]


def _get(key, **params):
    params["api_key"] = key
    url = f"{DISCOVER}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    return {}


def discover(year, max_films=60, key=None):
    """Return raw TMDB movie dicts for the year, filtered and sorted by vote count."""
    key = key or tmdb.load_key()
    found, page = [], 1
    while len(found) < max_films and page <= 10:
        data = _get(
            key,
            primary_release_year=year,
            sort_by="vote_count.desc",
            **{"vote_count.gte": 500, "with_runtime.gte": 80},
            without_genres=DOCUMENTARY_ID,
            page=page,
        )
        results = data.get("results") or []
        if not results:
            break
        found.extend(results)
        if page >= (data.get("total_pages") or 1):
            break
        page += 1

    # keep order by votes, drop duplicates by id
    seen, uniq = set(), []
    for m in found:
        if m["id"] in seen:
            continue
        seen.add(m["id"])
        uniq.append(m)
    return uniq[:max_films]


def build_group(year, max_films=60):
    """Discover the year's films, pull details, and keep the ones passing every filter.

    Returns (metas, dropped_reasons) where metas are ready for model.predict_new_group.
    """
    key = tmdb.load_key()
    candidates = discover(year, max_films=max_films, key=key)

    metas, dropped = [], []
    for m in candidates:
        d = tmdb.detail(m["id"], key)
        if not d:
            dropped.append({"film": m.get("title"), "reason": "no detail from TMDB"})
            continue
        budget = d.get("budget") or 0
        revenue = d.get("revenue") or 0
        runtime = d.get("runtime") or 0
        votes = d.get("vote_count") or 0
        if budget <= 0 or revenue <= 0:
            dropped.append({"film": d["title"], "reason": "budget or revenue missing"})
            continue
        if runtime < 80:
            dropped.append({"film": d["title"], "reason": "runtime under 80"})
            continue
        if votes < 500:
            dropped.append({"film": d["title"], "reason": "fewer than 500 votes"})
            continue
        if "Documentary" in (d.get("genres") or []):
            dropped.append({"film": d["title"], "reason": "documentary"})
            continue
        metas.append(d)

    return metas, dropped
