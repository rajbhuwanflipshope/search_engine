# Flipshope Search API

Product search for Flipshope. The API takes what a user typed (or a product title) and returns
the 100 most relevant product ids from about 10.7 million products. The products come from
MongoDB (`fs_graph.price_graph`) and are searched in OpenSearch.

This README covers what every folder and file does, how to run each part, and how to check
that everything is working.

- [Quick status check](#quick-status-check)
- [How a search works](#how-a-search-works)
- [Folders and files](#folders-and-files)
- [Running the API](#running-the-api)
- [Settings (.env)](#settings-env)
- [Reading the logs](#reading-the-logs)
- [Daily index merge](#daily-index-merge)
- [Warm-up after merge and restart](#warm-up-after-merge-and-restart)
- [Data pipeline: getting products into OpenSearch](#data-pipeline-getting-products-into-opensearch)
- [Tests and quality checks](#tests-and-quality-checks)
- [Troubleshooting](#troubleshooting)

---

## Quick status check

Run these on the server, from the project folder (`cd /root/search_engine`).

| What | Command | Good result |
|---|---|---|
| Is the API process running? | `pm2 status` | `py_prod_search` shows `online` |
| Does the API answer? | `curl -s localhost:8001/health` | `{"status":"ok"}` |
| Does search work? | `curl -s -X POST localhost:8001/search -H 'Content-Type: application/json' -d '{"job_id":"t","query":"ps5"}' \| head -c 300` | starts with `{"job_id":"t","similar_products":[{"_id":...` |
| Recent searches and their speed | `pm2 logs py_prod_search --lines 50 --nostream \| grep -E "query\|search_request_timing"` | one line per search, `result_count=100` for most |
| Watch searches live | `pm2 logs py_prod_search` (Ctrl+C to stop) | new lines appear as people search |
| Is OpenSearch healthy? | `curl -s localhost:9200/_cluster/health?pretty` | `"status" : "green"` |
| How many products are indexed? | `curl -s "localhost:9200/_cat/indices/products-v2?v"` | `docs.count` about 10.7M |
| Daily merge: last runs and next run | `pm2 logs py_prod_search --lines 300 --nostream \| grep "index merge"` or `tail -20 logs/index_merge.log` | `merged in ...` or `skipped: already merged` |
| Warm-up: last runs | `pm2 logs py_prod_search --lines 300 --nostream \| grep warm-up` | `300 searches in ... s` |
| Daily merge: index state right now | `python Search/index_maintenance.py` | `segments per shard {0: 1, 1: 1, 2: 1}` once merged |
| Disk space | `df -h /` | under 90% used (OpenSearch stops taking product updates at 95%) |

Use the same Python that pm2 uses (`pm2 show py_prod_search`, line `interpreter`) when running
the scripts in this README on the server.

---

## How a search works

```
POST /search {"job_id": "...", "query": "ps5"}
  -> routes/search.py           answers repeats from a 5-minute cache; runs the search in a thread
  -> Search/search_service.py   SearchService.search(): store/price filters, ordering, filling up to 100
  -> Search/search_engine.py    search_products():
        1. spelling check            ("shose" -> "shoes", "hand bags" -> "handbags")
        2. clean the text            ("ac" -> "air conditioner", Hindi words, filler words)
        3. understand the query      category, brand, accessory or product, price ("under 5000")
        4. build the OpenSearch query   (Search/query_builder.py)
        5. run it, then filter and rank the hits (accessories after products, wrong models last, ...)
        6. fallbacks when too few results (relaxed words, close spellings, similar products)
  <- {"job_id": "...", "similar_products": [{"_id": "<product id>", "score": 62.7}, ...]}
```

- The request can send the text as `query`, `title` or `search_query`; they work the same.
- The response order is the ranking. `score` is for information only; it is not sorted.
- Results never come from a list written for one product: every rule works from the catalog
  data itself (word counts, categories, titles).

---

## Folders and files

```
search_api/
├── run.py                  start the API (used by pm2)
├── app.py                  the FastAPI app: search routes + daily index merge
├── opensearch_conn.py      loads .env and creates the one shared SearchService
├── routes/search.py        POST /search and GET /health
├── Search/                 the search engine itself
├── data_pipeline/          scripts that load and fix products in OpenSearch
├── tests/                  regression tests and quality evaluations
├── test_api.py             quick check that the API answers correctly
├── requirements.txt        Python packages
├── .env.example            all settings, with example values (copy to .env)
└── logs/                   written at run time (not in git)
```

### Top level

| File | What it does | How to run |
|---|---|---|
| `run.py` | Starts the API with uvicorn: host, port and number of workers come from `.env` (`SEARCH_API_HOST`, `SEARCH_API_PORT` 8001, `SEARCH_API_WORKERS` 2). This is what pm2 runs. | `python run.py` |
| `app.py` | Creates the FastAPI app, adds the routes from `routes/search.py`, and at startup schedules the [daily index merge](#daily-index-merge). | started by `run.py` |
| `opensearch_conn.py` | Loads `.env` / `Search/.env`, puts `Search/` on the import path, and creates one `SearchService` per worker (prints `search_ready` when done). | imported by the routes |
| `routes/search.py` | The API endpoints. `POST /search`: the search, with a 5-minute result cache (`SEARCH_RESULT_CACHE_TTL_SECONDS`), at most 8 searches at once per worker plus 32 waiting (`SEARCH_MAX_ACTIVE`, `SEARCH_MAX_QUEUED`; more than that gets HTTP 503 "Search is busy"), and identical searches arriving together run once. `GET /health`: returns `{"status":"ok"}`. | part of the API |
| `test_api.py` | Calls the routes directly and checks the answer format (`job_id` + `similar_products`) and the empty-text case. | `python test_api.py` |
| `requirements.txt` | Python packages for the API and scripts. | `pip install -r requirements.txt` |
| `.env.example` | Every setting with an example value. Copy to `.env` and fill in. `.env` is never committed. | — |

### `Search/` — the search engine

| File | What it does |
|---|---|
| `search_service.py` | `SearchService`: the entry point the API calls. Loads the category list (taxonomy) and catalog vocabularies at startup, calls the engine, applies store and price filters, puts accessories and weak matches after real products, and fills the list up to 100 with titles that contain all the query words. |
| `search_engine.py` | The core: spelling correction (`suggest_correction`, using word counts from the catalog), query understanding (`resolve_query_intent`: category, brand, accessory, price), running the main query, filtering and ranking hits (`post_process_search_hits`), and the fallback searches. |
| `query_builder.py` | Builds the OpenSearch query: exact and close word matches, phrase boosts, category and brand boosts, and down-ranking of accessories and "for <product>" listings. |
| `nlp_utils.py` | Text handling: cleaning and normalizing (`clean_and_normalize_text`), Hindi transliteration, synonyms, singular/plural variants, price parsing ("under 5000"), keyword-stuffed and combo listing checks. |
| `taxonomy_learner.py` | Category names and ids, and vocabularies learned from the catalog at startup: device words, accessory words, popular brands. |
| `os_cache.py` | Short cache (5 minutes, `SEARCH_CACHE_TTL_SECONDS`) in front of OpenSearch, so repeated internal queries are not sent again; plus `TTLCache` used for word counts and category votes. |
| `index_maintenance.py` | The [daily index merge](#daily-index-merge). |
| `warmup.py` | The [warm-up](#warm-up-after-merge-and-restart): counts what people search and runs the most popular searches after a merge and after the API starts. |
| `config.py` | Reads the settings from the environment and creates the OpenSearch and MongoDB clients. |
| `popularity_utils.py` | Computes a product's popularity from its price-history data (used by the sync). |
| `schemas.py` | Request and response models used by `search_service.py` and `api.py`. |
| `api.py` | An older standalone version of the API (GET and POST `/search`, `/index/products`, API keys). **Not used in production**: production runs `run.py` -> `app.py`. |
| `README.md` | Older notes for `api.py`. |
| `requirements.txt` | Packages for the older standalone `api.py`. |

### `data_pipeline/` — loading and fixing products

| File | What it does | Used now? |
|---|---|---|
| `sync_mongo_to_opensearch.py` | Copies products from MongoDB `price_graph` into OpenSearch (with rating, rating count and popularity), in parallel, resumable. Creates the index with the right mapping if it does not exist. | yes |
| `fix_misfiled_listings.py` | Finds products filed in the wrong category (for example Ayurvedic "tablets" under Tablets) by checking which category their most similar products are in, and moves them. Dry run by default; writes a report and an undo file. | yes, when needed |
| `export_local_opensearch.py` | Saves an index to a `.jsonl.gz` file. | to copy an index between servers |
| `import_opensearch_jsonl.py` | Loads such a file into OpenSearch. | to copy an index between servers |
| `update_popularity_to_opensearch.py` | Adds rating and popularity to an existing `products-v1` index. | older v1 setup |
| `create_index.py`, `extract_products.py`, `test_bulk_index.py` | The first pipeline: create `products-v1`, export Mongo to `products.jsonl`, bulk-load it. Replaced by `sync_mongo_to_opensearch.py`. | older v1 setup |
| `README.md` | Notes on the older v1 scripts. | — |

### `tests/` — checking search quality

| File | What it does |
|---|---|
| `run_regression.py` | Runs every case in `regression_cases.json` (about 160 real queries with rules such as "top 5 must contain 'bottle'", "must not contain 'cover'") and prints PASS/FAIL. Run it after every change. |
| `regression_cases.json` | The regression cases. Add a case when you fix a query, so it stays fixed. |
| `evaluate_queries.py` | Grades the top 5 results of real user queries (GOOD / OK / BAD) and writes a CSV to `tests/eval_reports/`. |
| `evaluate_depth.py` | Checks all 100 results per query: how many are relevant at ranks 1–10, 11–50, 51–100. |

### Written at run time (not in git)

| Path | What it is |
|---|---|
| `logs/index_merge.log` | History of the daily index merge and the warm-ups. |
| `logs/popular/searches_<pid>.json` | Each API worker's most frequent searches, saved every 5 minutes; files older than 7 days are deleted. The warm-up reads them. |
| `logs/warmup.claimed` | Marks that one worker is doing the warm-up at API start. |
| `logs/index_merge_<index>_<date>.claimed` | Marks that a day's merge was taken by one API worker. Deleted after a week. |
| `logs/misfiled_*.csv` | Reports and undo files from `fix_misfiled_listings.py`. |
| `sync_state/` | Progress of `sync_mongo_to_opensearch.py`, so a stopped sync resumes. |
| `sync_checkpoint.json`, `popularity_checkpoint.json` | Progress files of the sync and the older popularity updater. |
| `tests/eval_reports/` | CSV results of the evaluations. |

---

## Running the API

First time:
```bash
pip install -r requirements.txt
cp .env.example .env        # then fill in MONGO_URI, OPENSEARCH_* and OPENSEARCH_INDEX=products-v2
python test_api.py          # should end with "All Search API tests passed successfully!"
```

Start with pm2 (production):
```bash
pm2 start run.py --name py_prod_search --interpreter python3
pm2 save
```

Deploy a new version:
```bash
cd /root/search_engine
git pull
pm2 restart py_prod_search
pm2 logs py_prod_search --lines 30 --nostream     # look for "search_ready" twice and "Application startup complete"
```

Run locally (development):
```bash
python run.py                         # http://127.0.0.1:8001
SEARCH_API_PORT=8011 python run.py    # another port
```

---

## Settings (.env)

The API reads `search_api/.env` and `search_api/Search/.env`. Only the first group is required.

| Setting | Default | What it does |
|---|---|---|
| `OPENSEARCH_HOST`, `OPENSEARCH_PORT` | `localhost`, `9200` | Where OpenSearch runs. (`OPENSEARCH_URL`, `OPENSEARCH_USER`, `OPENSEARCH_PASSWORD`, `OPENSEARCH_USE_SSL`, `OPENSEARCH_VERIFY_CERTS` for a hosted cluster.) |
| `OPENSEARCH_INDEX` | `products-v1` | The index to search. Production: `products-v2`. |
| `MONGO_URI`, `MONGO_DB`, `MONGO_COLLECTION` | —, `fs_graph`, `price_graph` | MongoDB, for the sync and `fix_misfiled_listings.py --mongo`. |
| `SEARCH_API_HOST`, `SEARCH_API_PORT`, `SEARCH_API_WORKERS` | `0.0.0.0`, `8001`, `2` | Where the API listens and how many worker processes. Each worker uses its own memory; OpenSearch, not the workers, limits speed. |
| `SEARCH_RESULT_CACHE_TTL_SECONDS`, `SEARCH_RESULT_CACHE_MAX_SIZE` | `300`, `5000` | Result cache per worker: 5 minutes, 5,000 queries. |
| `SEARCH_CACHE_TTL_SECONDS`, `SEARCH_OS_CACHE_MB` | `300`, `64` | Cache of internal OpenSearch queries: 5 minutes, 64 MB per worker. |
| `SEARCH_MAX_ACTIVE`, `SEARCH_MAX_QUEUED` | `8`, `32` | Searches running at once and waiting, per worker. Beyond that: HTTP 503. |
| `SEARCH_CANDIDATE_MULTIPLIER` | `1.5` | How many extra candidates to fetch before filtering. |
| `OPENSEARCH_POOL_MAXSIZE` | `20` | Connections to OpenSearch per worker. |
| `INDEX_MERGE_AT` | `04:00` | Time of the daily index merge, India time. `off` turns it off. |
| `WARMUP_QUERIES` | `300` | How many popular searches the warm-up runs. `0` turns the warm-up (and the counting) off. |
| `IMAGE_URL_FIELD` | `imgurl` | Image field name when product details are read from MongoDB. |
| `REQUIRE_API_KEY`, `SEARCH_API_KEYS` | `false` | Only for the older `Search/api.py`. Production access control is done by the website in front of the API. |

---

## Reading the logs

`pm2 logs py_prod_search` shows the API's log. The lines you will see:

**A search** (three lines per search, matched by `job_id`):
```
[INFO] search_api: job_id 7f3a... query ps5
[INFO] Search.search_service: search_timing query_len=3 correction_ms=7.1 search_engine_ms=522.6 mongo_stock_ms=0.0 total_ms=531.0 candidate_limit=150 results=100
[INFO] search_api: search_request_timing job_id=7f3a... elapsed_ms=578.3 result_count=100
INFO:     <caller ip>:0 - "POST /search HTTP/1.1" 200 OK
```
- `query` — what was searched.
- `correction_ms` — spelling check; `search_engine_ms` — finding and ranking; `elapsed_ms` — the whole request.
- A repeat within 5 minutes comes from the cache: only the first and last line, `elapsed_ms` under 1.
- `503` instead of `200`: the worker was full (see `SEARCH_MAX_ACTIVE`). `500`: an error; the traceback is just above it.

**API start:**
```
search_ready                                          (once per worker)
[INFO] index_merge: daily index merge scheduled at 04:00 India time for products-v2; next run 2026-12-17 04:00
INFO:     Application startup complete.
[INFO] warmup: warm-up (API start): running 300 popular searches            (about 20 s after start, one worker)
[INFO] warmup: warm-up (API start): 300 searches in 95 s (median 280 ms, slowest 2100 ms)
[INFO] warmup: warm-up (API start): skipped, another worker is doing it     (the other worker)
```

**Daily index merge** (also in `logs/index_merge.log`):
```
[INFO] index_merge: index merge started: index=products-v2 segments per shard={0: 19, 1: 17, 2: 19} deleted copies=0 (disk use during merge at most 92%)
[INFO] index_merge: index merge running: 1 min, segments per shard {0: 1, 1: 17, 2: 19} (2 of 3 shards still to merge)
[INFO] index_merge: daily index merge 2026-12-17: merged in 3.4 min: segments per shard {0: 19, 1: 17, 2: 19} -> {0: 1, 1: 1, 2: 1}
[INFO] warmup: warm-up (after index merge): running 300 popular searches
[INFO] warmup: warm-up (after index merge): 300 searches in 120 s (median 350 ms, slowest 2700 ms)
[INFO] index_merge: next index merge: 2026-12-18 04:00 India time
[INFO] index_merge: daily index merge 2026-12-17: taken by another API worker       (the other worker)
```
or, when nothing needs doing:
```
[INFO] index_merge: daily index merge 2026-12-18: skipped: already merged
```

Useful filters:
```bash
pm2 logs py_prod_search --lines 500 --nostream | grep "query "                   # what people searched
pm2 logs py_prod_search --lines 500 --nostream | grep search_request_timing      # how long each took
pm2 logs py_prod_search --lines 500 --nostream | grep "result_count=0"           # searches with no results
pm2 logs py_prod_search --lines 500 --nostream | grep -E "Traceback|ERROR"       # errors
pm2 logs py_prod_search --lines 500 --nostream | grep "index merge"              # daily merge
pm2 logs py_prod_search --lines 500 --nostream | grep warm-up                    # warm-ups
```

---

## Daily index merge

**Why:** the sync adds products to the index in many small pieces ("segments"), and each search
has to look in every piece. Merging them into one piece per shard made searches about 25% faster
in OpenSearch (with today's server: about twice as fast end to end, together with other changes).

**When:** every day at `INDEX_MERGE_AT` (default 04:00 India time). It runs inside the API, so
there is nothing else to set up. With 2 API workers, the first worker to reach 04:00 takes the
day (`logs/index_merge_<index>_<date>.claimed`); the other skips. If the API is down at 04:00,
that day is skipped.

**It skips the merge when:**
- the index is already merged (one segment per shard, no deleted copies);
- a merge is already running;
- the merge would take the disk past 94% (OpenSearch blocks product updates at 95%).

**While it runs** (a few minutes): searches keep working, a bit slower. It uses one CPU core,
little memory, and about one shard's size of extra disk (about 1.1 GB) until it finishes.
Right after a merge the new index files are not in memory yet, so the same worker then runs the
[warm-up](#warm-up-after-merge-and-restart).

**Check and run by hand:**
```bash
python Search/index_maintenance.py          # index state, what a merge would do, last log lines (changes nothing)
python Search/index_maintenance.py --now    # merge now
tail -20 logs/index_merge.log               # history
curl -s "localhost:9200/_cat/segments/products-v2?h=shard" | sort | uniq -c    # segments per shard
```

**Change the time or turn it off:** set `INDEX_MERGE_AT=03:30` or `INDEX_MERGE_AT=off` in
`.env`, then `pm2 restart py_prod_search`.

---

## Warm-up after merge and restart

**Why:** the first search that needs a piece of the index reads it from disk, which can take
seconds. Right after the daily merge (new index files) and after the API starts (empty caches),
the first users would wait.

**What it does:** the API counts the searches it receives. Each worker saves its most frequent
searches to `logs/popular/` every 5 minutes. A warm-up adds up the last 7 days and runs the top
`WARMUP_QUERIES` (300) searches one at a time in the background, the same way a user's search
runs, so the data those searches need is in memory before users ask. The searches come from real
traffic only; there is no list kept by hand.

**When:**
- after the daily merge, when the merge changed the index (run by the worker that merged);
- about 20 seconds after the API starts (one worker; the other skips).

It takes 1–3 minutes on the server and uses about one CPU core while it runs. Searches keep
working normally meanwhile. On the very first start there is nothing recorded yet, so it logs
`skipped, no searches recorded yet`.

**Check:** `pm2 logs py_prod_search --lines 500 --nostream | grep warm-up`, or `tail -20
logs/index_merge.log`. **Turn off:** `WARMUP_QUERIES=0` in `.env`, then `pm2 restart py_prod_search`.

---

## Data pipeline: getting products into OpenSearch

**Sync MongoDB to OpenSearch** (the main way products get into search):
```bash
python -u data_pipeline/sync_mongo_to_opensearch.py --index products-v2 --workers 6
# stopped or crashed: run the same command again; it resumes from sync_state/
# start over: add --fresh
```
Each product is written whole, so the index always matches MongoDB, including its category.

**Fix products filed in the wrong category:**
```bash
# 1. report only (changes nothing): what would move out of Tablets (406), titles with "tablet"
python data_pipeline/fix_misfiled_listings.py --subcat 406 --word tablet --to-cat 9,7
# 2. open logs/misfiled_406_<time>.csv, delete rows that should not move, save it
# 3. apply exactly that file, to OpenSearch and MongoDB (without --mongo the next sync undoes it)
python data_pipeline/fix_misfiled_listings.py --from-report logs/misfiled_406_<time>.csv --apply --mongo
# undo
python data_pipeline/fix_misfiled_listings.py --undo logs/misfiled_undo_406_<time>.csv --mongo
```
`--mongo` needs `MONGO_URI` in `.env`. Run `python data_pipeline/fix_misfiled_listings.py --help`
for all options.

**Copy an index to another server:**
```bash
python data_pipeline/export_local_opensearch.py --index products-v2              # -> data_pipeline/products_v2.jsonl.gz
python data_pipeline/import_opensearch_jsonl.py data_pipeline/products_v2.jsonl.gz --index products-v2
```

---

## Tests and quality checks

```bash
python test_api.py                                  # API answers in the right format
python tests/run_regression.py                      # all regression cases (a few minutes)
python tests/run_regression.py -k ps5 -v            # cases containing "ps5", showing the top results
python tests/run_regression.py --save-baseline      # remember today's top-10 per query
python tests/run_regression.py --diff               # which queries' top-10 changed since then
```

Quality over real user queries (needs `../search_eval/app_search_queries.csv`, which is not in this repo):
```bash
python tests/evaluate_queries.py --top 2000 --out my_run.csv      # top 5 of the 2,000 most-searched queries
python tests/evaluate_depth.py --top 1000 --tail 500 --out depth.csv   # all 100 results per query
```
Reports go to `tests/eval_reports/`. Compare a run with an earlier one before deploying a
ranking change.

---

## Troubleshooting

**The website's search does not work.**
1. `curl -s localhost:8001/health` and the test search from the [status table](#quick-status-check).
   If they work, the API is fine: check the website's server and its logs.
2. `pm2 logs py_prod_search --lines 100 --nostream`: are the website's searches arriving
   (`POST /search` lines)? If not, the website is not reaching the API.
3. `pm2 status`: if `py_prod_search` is not `online`, `pm2 restart py_prod_search` and read the log.

**Searches are slow.**
- `grep search_request_timing` in the log: which part is slow (`correction_ms`, `search_engine_ms`)?
- `curl -s "localhost:9200/_cat/segments/products-v2?h=shard" | sort | uniq -c`: many segments
  per shard means the daily merge has not run; see `grep "index merge"` in the log.
- `free -h`: a full swap slows OpenSearch down.

**Results look wrong after a change.** Run `python tests/run_regression.py -v` and compare with
the last run. Every fix must come from the catalog data, never from a list for one product.

**Disk almost full.** `df -h /`. At 95% OpenSearch makes the index read-only: searches still
work but the sync can no longer update products. The daily merge does not run above 94%.
