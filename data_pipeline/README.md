# Data Pipeline & Ingestion Tools

These scripts are used for offline setup, extraction, and ingestion into the OpenSearch cluster:

1. **`create_index.py`**: Creates the `products-v1` index in OpenSearch with custom BM25 similarity, n-gram tokenizers, and field mappings.
2. **`extract_products.py`**: Extracts products directly from MongoDB (`fs_graph.price_graph`) and formats them for indexing.
3. **`test_bulk_index.py`**: Performs high-throughput batch indexing into OpenSearch with automatic checkpoint recovery and error handling.

