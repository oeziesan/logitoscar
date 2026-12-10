# logitoscar

Predicting the Best Picture winner of the Academy Awards with a conditional logit
model, served through a small local web app.

---

## Abstract

Every year the Academy nominates five to ten films for Best Picture, and exactly one
of them wins. That makes the problem a choice among a known set of options rather than
a yes/no question. Predicting "will this film win any Oscar" would be a different and
easier task, and it is not the one this project takes on.

The model is a conditional logit (the fixed-effects logit developed by McFadden),
fitted with `survival::clogit` in R. One ceremony is one group, called a stratum. The
model compares the nominees inside that stratum and returns a probability for each,
so the probabilities in a year always sum to one. There is no global intercept, because
the comparison is always relative to the other films on the same ballot.

What the model gets to see, before any winner is known:

| Feature | Why it is here |
|---|---|
| runtime | longer prestige films win more often than short ones |
| vote average, vote count | how the audience received the film |
| popularity | a rough measure of current attention |
| ROI (revenue / budget) | return matters more than raw budget, and the two are otherwise collinear |
| is English, genre count, genre flags | a plain read on the kind of film the Academy tends to reward |

The model never uses the number of nominations a film has, the number of Oscars it won,
or any awards string. All three are known only after the fact, and using them would make
the accuracy meaningless.

Because budget and audience figures shift so much across the decades (a 1920s budget and
a 2010s budget are not on the same scale, and TMDB vote counts grew by roughly two orders
of magnitude), each numeric feature is z-scored inside its own group. The model then
compares position relative to the other nominees, not raw dollars.

---

## Data

- Source: [The Oscar Award on Kaggle](https://www.kaggle.com/datasets/unanimad/the-oscar-award),
  file `full_data.csv`, which already carries an IMDb id for each film.
- 621 Best Picture nominees across 98 ceremonies, from 1927 to 2025. Every ceremony has
  exactly one winner, which is the precondition for a conditional logit.
- Metadata comes from TMDB. The pipeline looks each film up by its IMDb id rather than
  searching by title, so coverage stays near 100 percent in every decade. Searching by
  title was the weak spot in early drafts: short titles like *Wings* or *Cavalcade* match
  the wrong film too easily.

Ceremony 98 (the 2025 films, awarded in 2026) is confirmed: One Battle after Another
won, and the model had it first. Ceremony 99 has no nominee list yet, so it is the only
one the data cannot speak to.

---

## Metrics and evaluation

The question a choice model answers is "which one of these, and how sure", so accuracy
in the usual classification sense does not fit. The metrics here rank the true winner
against the rest of the field:

| Metric | Meaning |
|---|---|
| **Top-1** | share of ceremonies where the real winner is the model's first choice |
| **Top-3** | share where the real winner lands in the model's top three |
| **MRR** | mean reciprocal rank of the true winner |
| **Mean rank** | average position of the true winner |
| **Log loss** | quality of the probabilities themselves, beyond the ordering |

### How it is tested

The main check is leave-one-ceremony-out (LOCO). For each ceremony, the model is trained
on every other ceremony and then scored on the one it was held out from. No film in a
test ceremony was ever seen during training for that fold, so the number reflects
prediction rather than memory. All 98 ceremonies with a confirmed winner are scored this
way.

### Results (LOCO, 98 ceremonies)

| Metric | Value |
|---|---|
| Top-1 | 44.9% |
| Top-3 | 83.7% |
| MRR | 0.654 |
| Mean rank | 2.21 |
| Log loss | 1.402 |
| Baseline: most-voted film | 34.7% |
| Baseline: biggest budget | 26.5% |
| McFadden pseudo-R2 | 0.30 |

The model beats the obvious shortcut of picking the most-voted film, 44.9 percent against
34.7 percent, though the gap is modest. It does far better on the 1930s through 2000s than
on the 2010s, where around one prediction in ten lands on top-1. That swing is a real
limitation and it is written up in `docs/METHOD.md`, along with the in-sample figure
(54.6 percent) that is deliberately not claimed as a result.

Two other split schemes live in `scripts/`: a single temporal cutoff and a rolling-origin
forward chain. LOCO is the one used for the headline numbers.

---

## Setup

Running the project needs Python 3.10 or newer. Nothing else. Replay works with no API
key and no internet, since the coefficients and data ship in the repo. Only ranking a
release year needs a TMDB key, because it reads TMDB live.

Get the repository first:

```bash
git clone https://github.com/oeziesan/logitoscar.git
cd logitoscar
```

### Install, by system

Every block ends with the same three steps: make a virtual environment, activate it,
install the requirements. Only the system package line changes.

**Windows (PowerShell, using winget)**

```powershell
winget install Python.Python.3.12
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `Activate.ps1` is blocked by the execution policy, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Ubuntu / Debian**

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Fedora**

```bash
sudo dnf install -y python3 python3-pip python3-virtualenv git
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Arch Linux and its derivatives**

```bash
sudo pacman -S --needed python python-pip git
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**macOS**

```bash
brew install python git
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`brew` here is Homebrew. Install it from [brew.sh](https://brew.sh) if you do not have
it. Do not use Apple's `/usr/bin/python3`, it is too old.

### Check it is ready

```bash
python cli.py health
```

You want the line `== status: SIAP ==` and `TMDB key: OK`, or `TMDB key: no` if you skip
the key. If it reports missing files, the clone is incomplete, so clone again.

### API key for ranking a year

Replay needs no key. Ranking a year does:

```bash
cp .env.example .env
# edit .env and set TMDB_API_KEY=your_key
```

A free key comes from [themoviedb.org settings](https://www.themoviedb.org/settings/api).
Without it the app still runs, and only that one section reports it needs a key.

### Run

```bash
./run.sh
```

That starts the server on `http://localhost:8000`. On Windows, use
`python -m uvicorn app.main:app --port 8000` instead, or run `run.py` from an editor.
Press `Ctrl + C` in that terminal to stop it.

To open the same page from a phone on the same wifi:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then browse to `http://<your-ip>:8000` from the phone, using `http` and the same network.
A firewall may block the port. Open it only on a network you trust, since the app has no
login, then close it afterwards.

---

## Optional: retraining the model

The app reads `coef.csv`, which is already fitted, so you never need R to run anything.
R is only for fitting the model again from the raw dataset.

That needs two things the repo does not ship:

- `data/raw/full_data.csv` from the Kaggle Oscar dataset, placed by hand
- R with the `survival` package, which ships with R itself

```bash
sudo apt install -y r-base          # Ubuntu / Debian, or the equivalent
Rscript -e "install.packages('survival', repos='https://cloud.r-project.org')"
```

Then rerun the stages in order:

```bash
python scripts/01_build_label.py
python scripts/02_fetch_tmdb.py     # needs TMDB_API_KEY
python scripts/04_build_train.py
Rscript scripts/05_train.R
python scripts/09_loco.py
```

Each script writes the same output when run again.

---

## What the app does

Three parts, all on one page:

1. **Replay an old ceremony.** Pick a year and see how the model ranked its nominees.
   The real winner is marked, and the page says plainly whether the model got it right.
2. **Rank a year before the Academy votes.** Pick a release year, say 2026, and the app
   pulls that year's films from TMDB, keeps the ones that look like real contenders
   (runtime, votes, reported money, no documentaries), and ranks what survives. The
   page prints the filters and the count, and warns that these are not the actual
   nominees. Expect some titles the Academy would never pick: the filters catch films
   big enough to have real numbers, and a wide comedy counts as big.
3. **Metrics.** The figures on the page are read from the report files at request time,
   so retraining the model updates them without editing the HTML.

There is also a command line for quick checks:

```bash
python cli.py health
python cli.py replay 96
```

---

## Repository layout

```
logitoscar/
├── run.sh                  one command to start the web app
├── cli.py                  command line for testing the model
├── run.py                  interactive entry point for VSCode
├── app/                    FastAPI app
│   ├── main.py             routes and the page
│   ├── model.py            loads coefficients, scores a group
│   ├── tmdb.py             TMDB lookups
│   └── static/             index.html and the hero image
├── scripts/                the pipeline, one file per stage
│   ├── 01_build_label.py   clean labels, check one winner per ceremony
│   ├── 02_fetch_tmdb.py    pull metadata for all films
│   ├── 04_build_train.py   build features, z-score within group
│   ├── 05_train.R          fit the conditional logit
│   ├── 07_evaluate.py      temporal split, for comparison
│   ├── 07_forward_chain.py rolling origin, for comparison
│   └── 09_loco.py          leave-one-ceremony-out, the main check
├── data/                   labels, metadata, training features, scaler notes
├── coef.csv                model coefficients the app reads
├── reports/                output of each pipeline stage
└── docs/METHOD.md          the full methodology and limitations
```

### Rerunning the pipeline

```bash
python scripts/01_build_label.py
python scripts/02_fetch_tmdb.py
python scripts/04_build_train.py
Rscript scripts/05_train.R
python scripts/09_loco.py
```

The first step needs `data/raw/full_data.csv` from Kaggle, and the second needs the TMDB
key. Each script writes the same output when run again.

---

## License and credits

Code is MIT, see `LICENSE`. The Kaggle dataset keeps its own license. Hero photograph by
Markus Spiske via the Unsplash License. Animated ASCII art by
[ASCII Magic](https://www.ascii-magic.com/). The favicon is drawn in the repo
(`app/static/favicon-king.svg`), a chess king for picking one piece out of a set.
