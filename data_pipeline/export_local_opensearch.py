import gzip
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from opensearchpy import helpers
from Search.config import get_opensearch_client, OPENSEARCH_INDEX

OUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "products_v1.jsonl.gz")


def main():
    os_client = get_opensearch_client(timeout=60)
    start = time.time()
    count = 0
    with gzip.open(OUT_FILE, "wt", encoding="utf-8", compresslevel=3) as f:
        for doc in helpers.scan(os_client, index=OPENSEARCH_INDEX, size=5000, scroll="10m"):
            rec = {"_id": doc["_id"], "_source": doc["_source"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            if count % 500000 == 0:
                rate = int(count / max(time.time() - start, 1))
                print(f"Exported {count:,} docs ({rate:,} docs/sec)", flush=True)
    mb = os.path.getsize(OUT_FILE) / (1024 * 1024)
    print(f"Export complete! {count:,} docs -> {OUT_FILE} ({mb:.1f} MB) in {(time.time()-start)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()

