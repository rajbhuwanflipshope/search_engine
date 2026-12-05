import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opensearchpy import helpers
from Search.config import get_opensearch_client, OPENSEARCH_INDEX

IN_FILE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "products_v1.jsonl.gz")


def iter_actions():
    with gzip.open(IN_FILE, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            yield {
                "_op_type": "index",
                "_index": OPENSEARCH_INDEX,
                "_id": rec["_id"],
                "_source": rec["_source"],
            }


def main():
    os_client = get_opensearch_client(timeout=60)
    os_client.indices.put_settings(index=OPENSEARCH_INDEX, body={"index": {"refresh_interval": "-1"}})
    start = time.time()
    total = 0
    for ok, _ in helpers.streaming_bulk(os_client, iter_actions(), chunk_size=2000, max_retries=5, raise_on_error=False):
        if ok:
            total += 1
            if total % 250000 == 0:
                rate = int(total / max(time.time() - start, 1))
                print(f"Imported {total:,} docs ({rate:,} docs/sec)", flush=True)
    os_client.indices.put_settings(index=OPENSEARCH_INDEX, body={"index": {"refresh_interval": "1s"}})
    os_client.indices.refresh(index=OPENSEARCH_INDEX)
    print(f"Import complete! {total:,} docs in {(time.time()-start)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()

