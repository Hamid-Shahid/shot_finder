# ShotFinder

Search your videos by what is said and what is shown, in English or Roman Hindi/Urdu.
This repo has the backend. The web page has its own repo, which goes in the folder `frontend/`.

## Start

```bash
./start.sh
```

Then open http://localhost:3100, add a folder, and search. Ctrl+C stops it.

First time on a new computer: install Docker, uv, Node 20+ and FFmpeg, copy `.env.example` to
`.env` and set a password, then run `cd backend && uv sync` and `cd frontend && npm install`.
AI models download by themselves the first time they are needed (about 2.6 GB).

## Parts

| Part | Where | Address |
|---|---|---|
| Web page (Next.js) | `frontend/` | localhost:3100 |
| API (FastAPI) | `backend/app/main.py` | localhost:8100 |
| Worker (Procrastinate) | `backend/app/worker.py` | |
| Database (Postgres + pgvector) | Docker, `shotfinder_db` | localhost:5434 |

Your videos are only read. Thumbnails, preview clips and AI models are kept in `data/`.

## Search results

Every shot has a match in percent. Shots below the "Minimum match" on the page are hidden behind a
"weaker matches" button. In our tests about 9 of 10 spoken shots rated 80% or more were right, and
about half of those rated 40-60%. The percentage for pictures is a rougher guess.

You can also say who: "Max Amini talking about hypnosis" looks for hypnosis in the speech, and
lifts the videos that have the name in the file name or say it often. Other videos match less, but
are never removed. The name says which video is meant, not whose voice is heard.

The rules are in `backend/app/query.py` (names) and `backend/app/search.py` (match).

## Change an AI model

Edit `backend/config.yaml`, restart, and press "Check for new videos". Only the affected steps
run again. After changing `text_search` or `match_check`, also run `quality/match_check.py` and
copy its numbers to `config.yaml`, or the percentages will be off.

To add a new provider, write one file in `backend/app/models/` that follows `base.py`, then add
one line to `registry.py`. New video sources work the same way in `backend/app/sources/`, and the
job queue is only in `backend/app/jobs.py`.

## Languages

"Hindi" here also means Urdu. Speech is cut into short pieces and each piece gets a language. A
small model makes a first guess. Where it guesses English, the English and the Hindi speech model
both listen, and English wins only if its model is clearly surer of its words. In a video that is
nearly all English, Hindi wins only if its model is the surer one. So one video can mix both
languages, and there is nothing to set per video.

What to expect:

- English and Hindi sentences are each written down by their own model.
- A sentence that mixes both goes to the Hindi model. Its English words are spelled by sound, for
  example "aai het seeraps". Searching for such words works less well.
- Urdu is very close to Hindi in speech and should work, but was not tested on its own yet.

The rules and their limits are in `backend/app/speech.py`.

## Checks

```bash
cd backend && uv run pytest          # uses a separate test database and fake models
cd frontend && npm run lint && npx tsc --noEmit
```

Three scripts measure quality. Their first lines explain how to use them.

```bash
cd backend
uv run python -m quality.speech_check   # how many words the speech models hear
uv run python -m quality.search_check   # how often a search finds the right moment
uv run python -m quality.match_check    # how fair the match percentages are (about 2 minutes)
```
