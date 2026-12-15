"""
Find and move listings filed in the wrong category, using the catalog itself (no word lists).

A listing's 20 most similar titles (more_like_this) vote on its category. "HIMALAYA Ashvagandha
tablet" filed under Tablets (406) has other Ashvagandha / Ayurvedic tablets as neighbours, filed
under Health, so it moves there; "Lenovo Tab M10 Tablet" has other tablets as neighbours and stays.
Only moves across parent categories (Electronics -> Health), never within one, and never into
"Others" (1401): those are judgement calls, not filing errors.

Dry run by default: writes a CSV report and changes nothing.

  # 1. report: what would move out of Tablets (406), for titles containing "tablet"
  python data_pipeline/fix_misfiled_listings.py --subcat 406 --word tablet

  # 2. apply to OpenSearch (search sees it at once); an undo file is written first
  python data_pipeline/fix_misfiled_listings.py --subcat 406 --word tablet --apply

  # 3. also fix MongoDB price_graph. Without this the next sync puts the old category back,
  #    because sync_mongo_to_opensearch.py copies sub_cat_id/category from Mongo.
  python data_pipeline/fix_misfiled_listings.py --subcat 406 --word tablet --apply --mongo

  # or review first: delete wrong rows from the report CSV, then apply exactly that file
  python data_pipeline/fix_misfiled_listings.py --from-report logs/misfiled_406_<time>.csv --apply --mongo

  # undo (OpenSearch, and Mongo with --mongo) from the undo file of a run
  python data_pipeline/fix_misfiled_listings.py --undo logs/misfiled_undo_406_<time>.csv [--mongo]

--to-cat 9 limits moves to one destination parent category (9 = Health and Fitness).
"""
import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from opensearchpy import OpenSearch, helpers

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "Search"))
load_dotenv(BASE_DIR / ".env")
load_dotenv()
load_dotenv(BASE_DIR / "Search" / ".env")

from taxonomy_learner import SUBCATEGORY_NAMES  # noqa: E402

OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "localhost")
OPENSEARCH_PORT = int(os.getenv("OPENSEARCH_PORT", "9200"))
DEFAULT_INDEX = os.getenv("OPENSEARCH_INDEX", "products-v2")
MONGO_URI = os.getenv("MONGO_URI") or os.getenv("MONGODB_URI")
MONGO_DB = os.getenv("MONGO_DB", "fs_graph")
LOG_DIR = BASE_DIR / "logs"


def parent(sid: str) -> str:
    """Parent category of a subcategory id: 406 -> 4, 1301 -> 13."""
    return str(sid)[:-2]


def sub_name(sid: str) -> str:
    return SUBCATEGORY_NAMES.get(str(sid), str(sid))


def candidates(client, index: str, subcat: str, word: str):
    query = {"bool": {"filter": [{"term": {"sub_cat_id": subcat}}]}}
    if word:
        query["bool"]["must"] = [{"match": {"title": word}}]
    for h in helpers.scan(client, index=index, query={"query": query}, _source=["title", "sub_cat_id"], size=1000):
        yield h["_id"], h["_source"].get("title") or ""


def neighbour_votes(client, index: str, ids: list, n: int) -> list:
    """For each id: Counter of the sub_cat_id of its n most similar titles (the listing itself excluded)."""
    body = []
    for i in ids:
        body.append({"index": index})
        body.append({
            "size": n,
            "_source": ["sub_cat_id"],
            "query": {"more_like_this": {
                "fields": ["title"],
                "like": [{"_index": index, "_id": i}],
                "min_term_freq": 1, "min_doc_freq": 2, "max_query_terms": 25,
                "minimum_should_match": "30%",
            }},
        })
    res = client.msearch(body=body)
    out = []
    for r in res.get("responses", []):
        hits = r.get("hits", {}).get("hits", []) if "error" not in r else []
        out.append(Counter(str(h["_source"].get("sub_cat_id")) for h in hits))
    return out


def find_moves(client, args) -> list:
    items = list(candidates(client, args.index, args.subcat, args.word))
    print(f"{len(items):,} listings in {args.subcat} ({sub_name(args.subcat)})"
          + (f" with '{args.word}'" if args.word else ""), flush=True)
    skip_to = set(args.skip_to.split(",")) if args.skip_to else set()
    moves, t0 = [], time.time()
    for start in range(0, len(items), args.batch):
        batch = items[start:start + args.batch]
        votes = neighbour_votes(client, args.index, [i for i, _ in batch], args.neighbours)
        for (doc_id, title), cnt in zip(batch, votes):
            # Neighbours filed under "Others" say nothing about where a listing belongs.
            cnt = Counter({s: n for s, n in cnt.items() if s not in skip_to})
            total = sum(cnt.values())
            if total < args.min_neighbours:
                continue
            # Vote by parent category: an Ashvagandha tablet's neighbours are spread over Nutrition,
            # General wellness and Home medical supplies, all Health; then the most common subcategory there.
            by_parent = Counter()
            for s, n in cnt.items():
                by_parent[parent(s)] += n
            to_cat, n = by_parent.most_common(1)[0]
            share = n / total
            to_sid = max((s for s in cnt if parent(s) == to_cat), key=lambda s: cnt[s])
            # Clear majority elsewhere, or (Holyco Turmeric Tablet: 1 of 20 neighbours is a tablet, the rest
            # split between Health and Skin care) hardly any neighbour where it is filed and a plurality elsewhere.
            own = by_parent.get(parent(args.subcat), 0) / total
            clear = share >= args.min_share or (own <= args.max_own_share and share >= args.min_plurality)
            if (to_cat != parent(args.subcat) and clear
                    and (not args.to_cat or to_cat in args.to_cat.split(","))):
                moves.append({"_id": doc_id, "title": title, "from_sub": args.subcat, "to_sub": to_sid,
                              "to_name": sub_name(to_sid), "share": round(share, 2), "neighbours": total})
        done = start + len(batch)
        if done % (args.batch * 20) == 0 or done == len(items):
            print(f"  {done:,}/{len(items):,} checked, {len(moves):,} to move ({time.time() - t0:.0f}s)", flush=True)
    return moves


def apply_moves(client, index: str, rows: list, mongo: bool, key_from: str, key_to: str):
    """Set sub_cat_id/category of each row's _id from row[key_from] to row[key_to]."""
    actions = ({"_op_type": "update", "_index": index, "_id": r["_id"],
                "doc": {"sub_cat_id": str(r[key_to]), "category": parent(r[key_to])}} for r in rows)
    ok, errors = helpers.bulk(client, actions, raise_on_error=False, chunk_size=500)
    print(f"OpenSearch: {ok:,} updated, {len(errors):,} errors", flush=True)
    client.indices.refresh(index=index)
    if not mongo:
        return
    if not MONGO_URI:
        sys.exit("MONGO_URI is not set: cannot update MongoDB.")
    from bson import ObjectId
    from pymongo import MongoClient, UpdateOne
    col = MongoClient(MONGO_URI)[MONGO_DB]["price_graph"]
    ops = []
    for r in rows:
        oid = ObjectId(r["_id"])
        cur = col.find_one({"_id": oid}, {"sub_cat_id": 1, "category": 1})
        if not cur:
            continue
        # keep Mongo's own types (int or str)
        cast = lambda old, new: int(new) if isinstance(old, int) else str(new)
        ops.append(UpdateOne({"_id": oid}, {"$set": {
            "sub_cat_id": cast(cur.get("sub_cat_id"), r[key_to]),
            "category": cast(cur.get("category"), parent(r[key_to])),
        }}))
    if ops:
        res = col.bulk_write(ops, ordered=False)
        print(f"MongoDB price_graph: {res.modified_count:,} updated", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=DEFAULT_INDEX)
    ap.add_argument("--subcat", help="subcategory to check, e.g. 406")
    ap.add_argument("--word", help="only listings whose title has this word, e.g. tablet")
    ap.add_argument("--to-cat", help="only moves into these parent categories, e.g. 9 or 9,7")
    ap.add_argument("--skip-to", default="1401", help="never move into these subcategories")
    ap.add_argument("--neighbours", type=int, default=20)
    ap.add_argument("--min-neighbours", type=int, default=10)
    ap.add_argument("--min-share", type=float, default=0.7, help="share of neighbours in one category")
    ap.add_argument("--max-own-share", type=float, default=0.1,
                    help="...or at most this share of neighbours in the listing's own category")
    ap.add_argument("--min-plurality", type=float, default=0.5, help="...and this share in one other category")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--apply", action="store_true", help="write the moves (default: report only)")
    ap.add_argument("--mongo", action="store_true", help="also update MongoDB price_graph")
    ap.add_argument("--undo", help="undo file of an earlier --apply run")
    ap.add_argument("--from-report", help="apply the moves listed in a (reviewed) report CSV")
    args = ap.parse_args()

    client = OpenSearch([{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}], timeout=120)
    LOG_DIR.mkdir(exist_ok=True)

    if args.undo:
        with open(args.undo, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"Undoing {len(rows):,} moves from {args.undo}")
        apply_moves(client, args.index, rows, args.mongo, "to_sub", "from_sub")
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.from_report:
        with open(args.from_report, encoding="utf-8-sig") as f:
            moves = [r for r in csv.DictReader(f) if r.get("_id")]
        args.subcat = moves[0]["from_sub"] if moves else "report"
        print(f"{len(moves):,} moves from {args.from_report}")
    else:
        if not args.subcat:
            ap.error("--subcat is required (or --from-report / --undo)")
        moves = find_moves(client, args)
        report = LOG_DIR / f"misfiled_{args.subcat}_{stamp}.csv"
        with open(report, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["_id", "title", "from_sub", "to_sub", "to_name", "share", "neighbours"])
            w.writeheader()
            w.writerows(moves)
        print(f"\nReport: {report}")
    for (to, name), n in Counter((m["to_sub"], m["to_name"]) for m in moves).most_common():
        print(f"  {n:6,} -> {to} {name}")
    for m in moves[:15]:
        print(f"     e.g. -> {m['to_sub']} ({float(m['share']):.0%}) {m['title'][:80]}")

    if args.apply and moves:
        undo = LOG_DIR / f"misfiled_undo_{args.subcat}_{stamp}.csv"
        with open(undo, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["_id", "from_sub", "to_sub"])
            w.writeheader()
            w.writerows({k: m[k] for k in ("_id", "from_sub", "to_sub")} for m in moves)
        print(f"Undo file: {undo}")
        apply_moves(client, args.index, moves, args.mongo, "from_sub", "to_sub")
    elif not args.apply:
        print("\nDry run: nothing changed. Add --apply to move them (and --mongo to fix MongoDB too).")


if __name__ == "__main__":
    main()
