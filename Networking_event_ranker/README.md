# Networking Event Ranker

A practical Dash web app for ranking networking and career events **by real-world value**, with special emphasis on **"don’t drive for nothing"** decisions.

This tool is designed for professionals who are open to travel (e.g. Boston/Cambridge) **only when the career signal is strong**—recruiters, hiring managers, structured networking—not vague mixers.

---

## What This App Does

* Upload a CSV of networking / career events
* Paste your resume **or upload a resume PDF**
* Score and rank events using:

  * **Resume fit** (TF‑IDF similarity)
  * **Logistics** (distance vs online)
  * **Career impact** (explicit hiring & networking signals)
* Enforce a **high‑signal travel gate** so long trips only surface when justified
* Inspect *why* an event ranked where it did
* Download the ranked table as CSV for planning

This is not a generic recommender—it encodes a **personal decision rule**:

> *“I may need to work in Boston, but I don’t want to drive there for nothing.”*

---

## Core Ranking Logic (High Level)

Each event receives several scores:

### 1. Resume Fit

Semantic similarity between your resume text and event text (title, description, tags, host, companies) using TF‑IDF.

### 2. Career Impact

Heuristic scoring based on **explicit career signals**, such as:

* Recruiters or hiring managers present
* Career fairs / job fairs
* Speed networking
* 1:1 meetings or office hours
* Named companies attending

This is the most important score for long-distance events.

### 3. Logistics

* Online events score well but no longer auto-win
* In-person events are penalized by distance

### 4. Far-Trip Gate ("B Rule")

For in-person events beyond a distance threshold (default ~140 miles):

* If **career impact ≥ threshold**, the event is allowed to rank normally
* Otherwise, its final score is heavily reduced

This ensures:

* Boston trips only surface when there’s a real chance of career payoff
* No accidental long drives for vague mixers

---

## Features

* CSV upload with messy-schema tolerance
* Resume input via text or PDF (text-based PDFs)
* Adjustable weighting (fit / logistics / impact)
* Transparent "Why this ranked here" explanation panel
* Download ranked results as CSV
* Docker-ready for future deployment

---

## Project Structure

```
.
├── app.py              # Main Dash application
├── requirements.txt    # Pinned Python dependencies
├── Dockerfile          # Production-ready container
├── .dockerignore       # Keeps images clean
└── README.md           # This file
```

---

## Running Locally (Without Docker)

```bash
pip install -r requirements.txt
python app.py
```

Then open:

```
http://localhost:8050
```

---

## Running with Docker

Build the image:

```bash
docker build -t networking-event-ranker .
```

Run it:

```bash
docker run --rm -p 8050:8050 networking-event-ranker
```

---

## Input CSV Expectations

The app is forgiving, but works best with columns like:

* `id`
* `title`
* `start_datetime`
* `is_online`
* `city`, `state`
* `description`
* `host_org`
* `event_type`
* `companies_attending`
* `cost_usd`
* `url`

Extra columns are ignored safely.

---

## Design Philosophy

* **Decision support > AI vibes**
* Encode real personal constraints explicitly
* Prefer understandable heuristics over opaque models
* Only add LLMs when they clearly earn their keep

This makes the tool trustworthy for actual planning, not just exploration.

---

## Future Ideas (Optional)

* Replace career-impact heuristics with a cached LLM judge
* Add "Worth the Drive" badges or filters
* Calendar export (ICS)
* Company-specific weighting presets

None of these are required for the tool to already be useful.

---

## Status

**Stable and usable.**

This version is intentionally frozen at a point where:

* the logic matches real-world decision-making
* additional complexity would be diminishing returns

---

## License

Internal / personal use for now. Add a license if you plan to share publicly.
