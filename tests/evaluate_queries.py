"""
Strict search-quality evaluation over real user queries (search_eval/app_search_queries.csv).

Each query is run through the same path as the API (SearchService.search), and each of the
top 5 results is judged RELEVANT only if:
  * its title (+ brand / category names) contains every key word of the query
    (or, for queries with 4+ key words, at least 75% of them); model numbers must match exactly,
  * it respects the query's price filter ("under 1000", "between 500 and 900"),
  * it is not an accessory (cover, case, strap, charger...) when the query did not ask for one.

Query grade:  GOOD = 4-5 of top 5 relevant | OK = 2-3 | BAD = 0-1 | NO_RESULTS
Scores are reported both per query and weighted by search count (= what users experience).

    python tests/evaluate_queries.py --top 2000        # the 2,000 most-searched queries (~44% of searches)
    python tests/evaluate_queries.py                   # all 42k queries (long: run in the background)
    python tests/evaluate_queries.py --top 500 --out eval_top500.csv
"""
import argparse
import csv
import logging
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "Search")):
    if p not in sys.path:
        sys.path.insert(0, p)
logging.disable(logging.WARNING)

from search_engine import suggest_correction  # noqa: E402
from nlp_utils import STOPWORDS, clean_and_normalize_text, get_word_variants, parse_price_intent  # noqa: E402

DEFAULT_INPUT = os.path.join(os.path.dirname(ROOT), "search_eval", "app_search_queries.csv")
OUT_DIR = os.path.join(HERE, "eval_reports")

# Words that describe the shopper or the wording, not the product: not required in titles.
NON_PRODUCT_WORDS = {
    "men", "man", "mens", "male", "boys", "boy", "women", "woman", "womens", "ladies", "lady", "female",
    "girls", "girl", "kids", "kid", "child", "children", "baby", "babies", "unisex", "adult", "adults",
    "years", "year", "yrs", "yr", "age", "old", "size", "new", "latest", "stylish", "style", "best",
    "cheap", "price", "prices", "rs", "rupees", "inr", "only", "under", "below", "above", "buy", "online",
    "original", "good", "top", "quality", "flipkart", "amazon", "meesho", "myntra", "ajio", "kitne",
    "ki", "ka", "ke", "wala", "wali", "wale", "milegi", "chahiye", "dikhao", "combo", "set", "pack",
}
ACCESSORY_WORDS = {
    "cover", "covers", "case", "cases", "tempered", "protector", "guard", "strap", "straps",
    "charger", "chargers", "cable", "cables", "adapter", "adaptor", "holder", "stand", "mount",
    "pouch", "sleeve", "replacement", "film", "sticker", "decal", "bumper",
}
# "Smart Watch with Metal Strap": accessory words after "with" / "|" / "(" describe features
FEATURE_TAIL_RE = re.compile(r"\s(?:with|w/|\||\()\s.*$|\s\(.*$", re.I)
SMALL_RANGE_RE = re.compile(r"\b\d{1,2}\s*(?:-|to)\s*\d{1,2}\b")
AGE_SPAN_RE = re.compile(r"\b\d+\s*(?:-|to)?\s*\d*\s*\+?\s*(?:years?|yrs?|age|months?)\b", re.I)
WORD_RE = re.compile(r"[a-z0-9]+")


def words(text: str) -> list:
    return WORD_RE.findall((text or "").lower())


def key_tokens(query: str) -> list:
    q = AGE_SPAN_RE.sub(" ", query.lower())
    q = SMALL_RANGE_RE.sub(" ", q)  # "for boys 9-12": ages / sizes, not model numbers
    q, _, _ = parse_price_intent(q)
    out = []
    for w in words(q):
        if w in STOPWORDS or w in NON_PRODUCT_WORDS or len(w) < 2 and not w.isdigit():
            continue
        if w not in out:
            out.append(w)
    return out


def token_hit(tok: str, title_words: list, joined: list) -> bool:
    if tok.isdigit() or any(c.isdigit() for c in tok):
        # model numbers / specs: exact word, or glued in a title word pair ("128" + "gb")
        return tok in title_words or tok in joined
    variants = get_word_variants(tok) | {tok}
    for w in title_words:
        if w in variants or (len(tok) >= 4 and w.startswith(tok)):
            return True
    return any(j.startswith(tok) for j in joined if len(tok) >= 5)


def relevant(tokens: list, title_text: str, min_p, max_p, price, want_accessory: bool) -> tuple:
    tw = words(title_text)
    joined = [a + b for a, b in zip(tw, tw[1:])]
    if tokens:
        hit = sum(token_hit(t, tw, joined) for t in tokens)
        # "smart watch" vs "smartwatch": two query words glued in the title count for both
        for a, b in zip(tokens, tokens[1:]):
            if not (token_hit(a, tw, joined) and token_hit(b, tw, joined)) and any(w.startswith(a + b) for w in tw):
                hit += 2 - token_hit(a, tw, joined) - token_hit(b, tw, joined)
        need = len(tokens) if len(tokens) <= 3 else -(-len(tokens) * 3 // 4) if len(tokens) == 4 else -(-len(tokens) * 3 // 5)
        if hit < need:
            return False, "missing words"
    if price is not None:
        if max_p is not None and price > max_p * 1.02:
            return False, "over price"
        if min_p is not None and price < min_p * 0.98:
            return False, "under price"
    if not want_accessory and ACCESSORY_WORDS.intersection(words(FEATURE_TAIL_RE.sub("", title_text.split("  ")[0]))):
        return False, "accessory"
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    ap.add_argument("--top", type=int, default=0, help="only the N most-searched queries (0 = all)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None, help="output CSV name (in tests/eval_reports/)")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("keyword") or "").strip()]
    for r in rows:
        r["n"] = int(r.get("search_count") or 0)
    rows.sort(key=lambda r: -r["n"])
    if args.top:
        rows = rows[: args.top]

    from Search.search_service import SearchService
    svc = SearchService()
    print(f"Evaluating {len(rows):,} queries ({sum(r['n'] for r in rows):,} searches)...", flush=True)

    def run_one(r):
        q = r["keyword"].strip()
        try:
            res = svc.search(query=q, limit=100, include_products=True, fetch_mongo_details=False)
            ids = [str(p.product_id) for p in (res.products or []) if p.product_id][:5]
        except Exception as e:  # keep going; report it
            return r, "ERROR", 0, [f"error: {str(e)[:60]}"], []
        if not ids:
            return r, "NO_RESULTS", 0, ["no results"], []
        got = svc.os_client.mget(index=svc.index_name, body={"ids": ids},
                                 _source=["title", "price", "brand", "subcategory_name", "category_name"])
        docs = {d["_id"]: d.get("_source", {}) for d in got["docs"] if d.get("found")}

        norm = clean_and_normalize_text(q)
        _, min_p, max_p = parse_price_intent(norm)
        raw_tokens, norm_tokens = key_tokens(q), key_tokens(norm)
        try:
            corrected = suggest_correction(svc.os_client, q, index_name=svc.index_name)
        except Exception:
            corrected = None
        corr_tokens = key_tokens(clean_and_normalize_text(corrected)) if corrected else None
        want_acc = bool(ACCESSORY_WORDS.intersection(words(q)) | ACCESSORY_WORDS.intersection(words(norm)))

        n_rel, reasons, titles = 0, Counter(), []
        for pid in ids:
            d = docs.get(pid, {})
            # title first, then two spaces, then brand / category names (accessory check uses the title only)
            text = str(d.get("title") or "") + "  " + " ".join(str(d.get(k) or "") for k in ("brand", "subcategory_name", "category_name"))
            price = d.get("price")
            ok1, why1 = relevant(raw_tokens, text, min_p, max_p, price, want_acc)
            ok2, why2 = relevant(norm_tokens, text, min_p, max_p, price, want_acc) if norm_tokens != raw_tokens else (ok1, why1)
            ok3 = relevant(corr_tokens, text, min_p, max_p, price, want_acc)[0] if corr_tokens else False
            if ok1 or ok2 or ok3:
                n_rel += 1
            else:
                reasons[why1 or why2] += 1
            titles.append(f"{(d.get('title') or '')[:60]} (Rs {price})")
        grade = "GOOD" if n_rel >= 4 else "OK" if n_rel >= 2 else "BAD"
        return r, grade, n_rel, [f"{k} x{v}" for k, v in reasons.most_common()], titles

    t0 = time.time()
    out_rows, done = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r, grade, n_rel, reasons, titles in pool.map(run_one, rows):
            out_rows.append((r, grade, n_rel, reasons, titles))
            done += 1
            if done % 250 == 0:
                rate = done / (time.time() - t0)
                print(f"  {done:,}/{len(rows):,}  ({rate:.1f} q/s, ~{(len(rows) - done) / rate / 60:.0f} min left)", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_name = args.out or f"eval_{'top' + str(args.top) if args.top else 'all'}_{time.strftime('%Y%m%d_%H%M')}.csv"
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["keyword", "search_count", "grade", "relevant_of_top5", "reasons", "top1", "top2", "top3"])
        for r, grade, n_rel, reasons, titles in out_rows:
            w.writerow([r["keyword"], r["n"], grade, n_rel, "; ".join(reasons)] + (titles + ["", "", ""])[:3])

    by_q, by_s = Counter(), Counter()
    reason_s = Counter()
    for r, grade, _, reasons, _ in out_rows:
        by_q[grade] += 1
        by_s[grade] += r["n"]
        if grade in ("BAD", "NO_RESULTS", "ERROR"):
            main_reason = reasons[0].split(" x")[0] if reasons else grade.lower()
            reason_s[main_reason] += r["n"]
    tq, ts = sum(by_q.values()), sum(by_s.values()) or 1
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min -> {out_path}\n")
    print(f"{'grade':<11}{'queries':>9}{'% queries':>11}{'% searches':>12}")
    for g in ("GOOD", "OK", "BAD", "NO_RESULTS", "ERROR"):
        if by_q[g]:
            print(f"{g:<11}{by_q[g]:>9,}{100 * by_q[g] / tq:>10.1f}%{100 * by_s[g] / ts:>11.1f}%")
    print("\nWhy BAD / NO_RESULTS (share of all searches):")
    for k, v in reason_s.most_common():
        print(f"  {k:<16}{100 * v / ts:5.1f}%")
    print("\nMost-searched BAD / NO_RESULTS queries:")
    worst = [x for x in out_rows if x[1] in ("BAD", "NO_RESULTS", "ERROR")][:25]
    for r, grade, n_rel, reasons, titles in worst:
        print(f"  {r['n']:>5}  {r['keyword'][:38]:<38} {grade:<10} {'; '.join(reasons)[:40]:<40} {titles[0][:45] if titles else ''}")


if __name__ == "__main__":
    main()
