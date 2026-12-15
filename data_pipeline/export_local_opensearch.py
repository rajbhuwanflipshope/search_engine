"""
Export an OpenSearch index to a gzipped JSON-lines file, one {"_id", "_source"} per line.
Pair with import_opensearch_jsonl.py to copy an index to another server without a Mongo sync.

  python data_pipeline/export_local_opensearch.py --index products-v2
  -> data_pipeline/products_v2.jsonl.gz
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

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=OPENSEARCH_INDEX, help=f"index to export (default {OPENSEARCH_INDEX})")
    ap.add_argument("--out", help="output file (default data_pipeline/<index>.jsonl.gz, '-' as '_')")
    args = ap.parse_args()
    out_file = args.out or os.path.join(HERE, args.index.replace("-", "_") + ".jsonl.gz")
    tmp_file = out_file + ".part"  # renamed only when complete, so a half file is never mistaken for a full one

    os_client = get_opensearch_client(timeout=60)
    expected = os_client.count(index=args.index)["count"]
    print(f"Exporting {expected:,} docs from '{args.index}' -> {out_file}", flush=True)

    start = time.time()
    count = 0
    with gzip.open(tmp_file, "wt", encoding="utf-8", compresslevel=6) as f:
        for doc in helpers.scan(os_client, index=args.index, size=5000, scroll="10m", preserve_order=False):
            rec = {"_id": doc["_id"], "_source": doc["_source"]}
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
            if count % 500000 == 0:
                rate = int(count / max(time.time() - start, 1))
                print(f"Exported {count:,} / {expected:,} docs ({rate:,} docs/sec)", flush=True)

    if count != expected:
        print(f"ERROR: exported {count:,} docs but the index has {expected:,}. Kept as {tmp_file}; not renamed.", flush=True)
        sys.exit(1)
    os.replace(tmp_file, out_file)
    mb = os.path.getsize(out_file) / (1024 * 1024)
    print(f"Export complete! {count:,} docs -> {out_file} ({mb:.1f} MB) in {(time.time()-start)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
