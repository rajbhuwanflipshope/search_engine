"""
Load a file made by export_local_opensearch.py into OpenSearch.
If the index does not exist it is created with the products-v2 mapping from sync_mongo_to_opensearch.py.
Re-running is safe: documents are written by _id, so existing ones are overwritten, not duplicated.

  python data_pipeline/import_opensearch_jsonl.py data_pipeline/products_v2.jsonl.gz --index products-v2
"""
import argparse
import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opensearchpy import helpers
from Search.config import get_opensearch_client, OPENSEARCH_INDEX
from data_pipeline.sync_mongo_to_opensearch import INDEX_BODY

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(os.path.dirname(HERE), "logs")


def iter_actions(in_file, index):
    with gzip.open(in_file, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            yield {"_op_type": "index", "_index": index, "_id": rec["_id"], "_source": rec["_source"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="the .jsonl.gz file to load")
    ap.add_argument("--index", default=OPENSEARCH_INDEX, help=f"target index (default {OPENSEARCH_INDEX})")
    args = ap.parse_args()

    os_client = get_opensearch_client(timeout=120)
    if not os_client.indices.exists(index=args.index):
        os_client.indices.create(index=args.index, body=INDEX_BODY)
        print(f"Created index '{args.index}' with the products-v2 mapping.", flush=True)
    else:
        print(f"Index '{args.index}' exists ({os_client.count(index=args.index)['count']:,} docs); loading into it.", flush=True)

    os.makedirs(LOG_DIR, exist_ok=True)
    fail_log = os.path.join(LOG_DIR, f"import_failed_{args.index}.jsonl")
    start = time.time()
    ok_count = failed = 0
    os_client.indices.put_settings(index=args.index, body={"index": {"refresh_interval": "-1"}})
    try:
        with open(fail_log, "w", encoding="utf-8") as flog:
            for ok, info in helpers.streaming_bulk(os_client, iter_actions(args.file, args.index), chunk_size=2000,
                                                   max_retries=5, initial_backoff=2, raise_on_error=False,
                                                   raise_on_exception=False, request_timeout=120):
                if ok:
                    ok_count += 1
                else:
                    failed += 1
                    flog.write(json.dumps(info, ensure_ascii=False, default=str) + "\n")
                    if failed <= 3:
                        print(f"FAILED: {json.dumps(info, default=str)[:300]}", flush=True)
                done = ok_count + failed
                if done % 250000 == 0:
                    rate = int(done / max(time.time() - start, 1))
                    print(f"Imported {ok_count:,} docs, {failed:,} failed ({rate:,} docs/sec)", flush=True)
    finally:
        os_client.indices.put_settings(index=args.index, body={"index": {"refresh_interval": "1s"}})
        os_client.indices.refresh(index=args.index)

    total = os_client.count(index=args.index)["count"]
    print(f"Import complete! {ok_count:,} written, {failed:,} failed in {(time.time()-start)/60:.1f} min. "
          f"Index '{args.index}' now has {total:,} docs.", flush=True)
    if failed:
        print(f"Failed documents are listed in {fail_log}", flush=True)
    else:
        os.remove(fail_log)


if __name__ == "__main__":
    main()
