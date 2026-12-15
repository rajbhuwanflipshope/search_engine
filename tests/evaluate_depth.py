"""
Depth evaluation: are all 100 results relevant, not just the top 5?

For each query: how many results come back, how many of them are relevant (same rules as
evaluate_queries.py) at ranks 1-10, 11-50 and 51-100, and how many catalog listings contain every
query word (an upper bound: if the catalog has 30 matching listings, 100 relevant results are impossible).

    python tests/evaluate_depth.py --top 1000 --tail 500 --out depth.csv
"""
import argparse
import csv
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from evaluate_queries import (  # noqa: E402  (sets up sys.path and logging)
    ACCESSORY_WORDS, DEFAULT_INPUT, OUT_DIR, key_tokens, relevant, words,
)
from nlp_utils import clean_and_normalize_text, parse_price_intent  # noqa: E402
from search_engine import suggest_correction  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--top", type=int, default=1000, help="the N most-searched queries")
    ap.add_argument("--tail", type=int, default=0, help="plus a random sample of N rarer queries")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="depth.csv")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("keyword") or "").strip()]
    for r in rows:
        r["n"] = int(r.get("search_count") or 0)
    rows.sort(key=lambda r: -r["n"])
    picked = rows[: args.top]
    if args.tail:
        rest = rows[args.top:]
        picked += random.Random(7).sample(rest, min(args.tail, len(rest)))
    for i, r in enumerate(picked):
        r["set"] = "top" if i < args.top else "tail"

    from Search.search_service import SearchService
    svc = SearchService()
    print(f"Depth-evaluating {len(picked):,} queries...", flush=True)

    def run_one(r):
        q = r["keyword"].strip()
        t0 = time.time()
        try:
            res = svc.search(query=q, limit=100, include_products=True, fetch_mongo_details=False)
            ids = [str(p.product_id) for p in (res.products or []) if p.product_id][:100]
        except Exception as e:
            return dict(r=r, err=str(e)[:80])
        ms = (time.time() - t0) * 1000
        docs = {}
        if ids:
            got = svc.os_client.mget(index=svc.index_name, body={"ids": ids},
                                     _source=["title", "price", "brand", "subcategory_name", "category_name"])
            docs = {d["_id"]: d.get("_source", {}) for d in got["docs"] if d.get("found")}

        norm = clean_and_normalize_text(q)
        _, min_p, max_p = parse_price_intent(norm)
        raw_t, norm_t = key_tokens(q), key_tokens(norm)
        try:
            corr = suggest_correction(svc.os_client, q, index_name=svc.index_name)
        except Exception:
            corr = None
        corr_t = key_tokens(clean_and_normalize_text(corr)) if corr else None
        want_acc = bool(ACCESSORY_WORDS.intersection(words(q)) | ACCESSORY_WORDS.intersection(words(norm)))

        rel, why = [], Counter()
        for pid in ids:
            d = docs.get(pid, {})
            text = str(d.get("title") or "") + "  " + " ".join(str(d.get(k) or "") for k in ("brand", "subcategory_name", "category_name"))
            price = d.get("price")
            ok1, w1 = relevant(raw_t, text, min_p, max_p, price, want_acc)
            ok2, w2 = relevant(norm_t, text, min_p, max_p, price, want_acc) if norm_t != raw_t else (ok1, w1)
            ok3 = relevant(corr_t, text, min_p, max_p, price, want_acc)[0] if corr_t else False
            rel.append(ok1 or ok2 or ok3)
            if not rel[-1]:
                why[w1 or w2] += 1

        # Catalog upper bound: listings whose title has every key word of the (corrected) query
        toks = corr_t or norm_t or raw_t
        avail = None
        if toks:
            body = {"query": {"bool": {"must": [{"match": {"title": {"query": " ".join(toks), "operator": "and"}}}]}}}
            pr = {k: v for k, v in (("gte", min_p), ("lte", max_p)) if v is not None}
            if pr:
                body["query"]["bool"]["filter"] = [{"range": {"price": pr}}]
            try:
                avail = svc.os_client._client.count(index=svc.index_name, body=body)["count"]
            except Exception:
                avail = None
        first_bad = next((docs.get(pid, {}).get("title", "")[:70] for pid, ok in zip(ids, rel) if not ok), "")
        return dict(r=r, n=len(ids), r10=sum(rel[:10]), r50=sum(rel[10:50]), r100=sum(rel[50:100]),
                    rel=sum(rel), avail=avail, ms=ms, why=why, first_bad=first_bad)

    out, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, o in enumerate(pool.map(run_one, picked), 1):
            out.append(o)
            if i % 250 == 0:
                print(f"  {i:,}/{len(picked):,} ({i / (time.time() - t0):.1f} q/s)", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, args.out)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["keyword", "search_count", "set", "results", "rel_1_10", "rel_11_50", "rel_51_100",
                    "relevant_of_100", "catalog_matches", "ms", "why_irrelevant", "first_irrelevant"])
        for o in out:
            r = o["r"]
            if "err" in o:
                w.writerow([r["keyword"], r["n"], r["set"], "ERROR", "", "", "", "", "", "", o["err"], ""])
                continue
            w.writerow([r["keyword"], r["n"], r["set"], o["n"], o["r10"], o["r50"], o["r100"], o["rel"],
                        o["avail"], round(o["ms"]), "; ".join(f"{k} x{v}" for k, v in o["why"].most_common()),
                        o["first_bad"]])
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
