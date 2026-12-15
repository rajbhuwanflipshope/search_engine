"""
Search regression test: runs every case in regression_cases.json through the same
search path the API uses, and checks the top results against each case's rules.

    python tests/run_regression.py                 # run all cases
    python tests/run_regression.py -k "iphone"     # only cases whose query contains "iphone"
    python tests/run_regression.py --save-baseline # remember today's top results
    python tests/run_regression.py --diff          # also list queries whose top results changed since the baseline

Case fields (only "q" is required):
    q           the search query
    top         how many top results to check (default 5)
    want        list of terms; a result "matches" if its title contains ANY of them
    min         how many of the top results must match "want" (default: all of them)
    need        list of terms that EVERY checked result must contain (all of them)
    ban         list of terms that must NOT appear in any checked result
    min_price   every checked result must cost at least this
    max_price   every checked result must cost at most this
    known       text: a known, not-yet-fixed problem. Failing is reported as KNOWN and does not
                fail the run; if it starts passing it is reported as FIXED.
    note        free text, why the case exists

Term matching is case-insensitive on word starts ("shoe" matches "shoes"), and also ignores
spaces and hyphens ("smart watch" matches "smartwatch", "t shirt" matches "t-shirt").
Exit code is 1 if any case FAILS, so this can gate an upload.
"""
import argparse
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "Search")):
    if p not in sys.path:
        sys.path.insert(0, p)

logging.disable(logging.WARNING)

CASES_FILE = os.path.join(HERE, "regression_cases.json")
BASELINE_FILE = os.path.join(HERE, "regression_baseline.json")


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip() + " "


def term_in(term: str, title_norm: str) -> bool:
    t = re.sub(r"[^a-z0-9]+", " ", term.lower()).strip()
    if not t:
        return False
    if re.search(r"(?<= )" + re.escape(t), title_norm):
        return True
    # "smart watch" should match "smartwatch" and "t shirt" match "t-shirt": compare against
    # single title words and adjacent word pairs joined, always from the start of a word.
    compact = t.replace(" ", "")
    words = title_norm.split()
    joined = words + [a + b for a, b in zip(words, words[1:])]
    return any(w.startswith(compact) for w in joined)


def check_case(case: dict, results: list) -> list:
    """Returns a list of problems (empty = pass). results: [{title, price}] in rank order."""
    problems = []
    top_n = int(case.get("top", 5))
    top = results[:top_n]
    if not top:
        return ["no results"]
    if len(top) < top_n and case.get("want"):
        problems.append(f"only {len(top)} results")

    want = case.get("want") or []
    if want:
        need_n = int(case.get("min", top_n))
        hits = sum(1 for r in top if any(term_in(w, _norm(r["title"])) for w in want))
        if hits < need_n:
            problems.append(f"{hits}/{len(top)} match {want} (need {need_n})")

    for term in case.get("need") or []:
        missing = [i + 1 for i, r in enumerate(top) if not term_in(term, _norm(r["title"]))]
        if missing:
            problems.append(f"'{term}' missing at rank {missing}")

    for term in case.get("ban") or []:
        found = [i + 1 for i, r in enumerate(top) if term_in(term, _norm(r["title"]))]
        if found:
            problems.append(f"banned '{term}' at rank {found}")

    lo, hi = case.get("min_price"), case.get("max_price")
    for i, r in enumerate(top):
        price = r.get("price")
        if price is None:
            continue
        if lo is not None and price < lo:
            problems.append(f"rank {i + 1} price {price:g} < {lo}")
        if hi is not None and price > hi:
            problems.append(f"rank {i + 1} price {price:g} > {hi}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", help="only run cases whose query contains this text")
    ap.add_argument("--save-baseline", action="store_true", help="save today's top-10 ids per query")
    ap.add_argument("--diff", action="store_true", help="list queries whose top-10 changed vs the baseline")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("-v", "--verbose", action="store_true", help="print top results for failing cases")
    args = ap.parse_args()

    with open(CASES_FILE, encoding="utf-8") as f:
        cases = [c for c in json.load(f)["cases"] if not args.k or args.k.lower() in c["q"].lower()]

    from Search.search_service import SearchService

    t0 = time.time()
    svc = SearchService()
    print(f"Search service ready in {time.time() - t0:.1f}s. Running {len(cases)} cases...\n", flush=True)

    def run_one(case):
        started = time.perf_counter()
        res = svc.search(query=case["q"], limit=100, include_products=True, fetch_mongo_details=False)  # same as the API (TOP_K=100)
        ms = (time.perf_counter() - started) * 1000
        ids = [str(p.product_id) for p in (res.products or []) if p.product_id]
        docs = {}
        if ids:
            got = svc.os_client.mget(index=svc.index_name, body={"ids": ids[:10]}, _source=["title", "price"])
            docs = {d["_id"]: d.get("_source", {}) for d in got["docs"] if d.get("found")}
        results = [{"id": i, "title": docs.get(i, {}).get("title", ""), "price": docs.get(i, {}).get("price")}
                   for i in ids[:10]]
        return case, results, ms

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(run_one, cases))

    baseline = {}
    if os.path.exists(BASELINE_FILE):
        with open(BASELINE_FILE, encoding="utf-8") as f:
            baseline = json.load(f)

    counts = {"PASS": 0, "FAIL": 0, "KNOWN": 0, "FIXED": 0}
    changed = []
    total_ms = []
    for case, results, ms in outcomes:
        total_ms.append(ms)
        problems = check_case(case, results)
        if case.get("known"):
            status = "KNOWN" if problems else "FIXED"
        else:
            status = "FAIL" if problems else "PASS"
        counts[status] += 1
        if status != "PASS":
            extra = f"   [known: {case['known']}]" if status == "KNOWN" else ""
            print(f"{status:5}  {case['q']:<40} {'; '.join(problems) or 'now passes - remove the known flag'}{extra}")
            if args.verbose and problems:
                for i, r in enumerate(results[: int(case.get('top', 5))], 1):
                    print(f"         {i}. {r['title'][:70]}  (Rs {r['price']})")
        ids10 = [r["id"] for r in results]
        if args.diff and case["q"] in baseline and baseline[case["q"]] != ids10:
            overlap = len(set(baseline[case["q"]]) & set(ids10))
            changed.append((case["q"], overlap))

    if args.diff:
        print(f"\nTop-10 changed vs baseline: {len(changed)} queries")
        for q, overlap in changed:
            print(f"  ~ {q:<40} {overlap}/10 same products")

    if args.save_baseline:
        for case, results, _ in outcomes:
            baseline[case["q"]] = [r["id"] for r in results]
        with open(BASELINE_FILE, "w", encoding="utf-8") as f:
            json.dump(baseline, f, indent=0)
        print(f"\nBaseline saved for {len(outcomes)} queries.")

    total_ms.sort()
    p50 = total_ms[len(total_ms) // 2] if total_ms else 0
    p95 = total_ms[int(len(total_ms) * 0.95) - 1] if total_ms else 0
    print(f"\nPASS {counts['PASS']}  FAIL {counts['FAIL']}  KNOWN {counts['KNOWN']}  FIXED {counts['FIXED']}"
          f"   |  latency p50 {p50:.0f} ms, p95 {p95:.0f} ms (parallel x{args.workers})")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
