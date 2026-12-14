import logging
import math
import os
import sys
import time
from typing import List, Optional, Tuple, Dict, Any

# Ensure parent directory (search_en) and package directory (Search) are on sys.path
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in [CURRENT_DIR, PARENT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
   
from config import (
    OPENSEARCH_INDEX,
    TARGET_STORE_IDS,
    STORE_DISPLAY_NAMES,
    IMAGE_URL_FIELD,
    get_opensearch_client,
    get_mongo_collection,
)
from nlp_utils import clean_title, normalize_query
from search_engine import (
    search_products,
    suggest_correction,
    build_taxonomy,
    find_mongo_products,
    get_nested_value,
    DYNAMIC_ACCESSORY_KEYWORDS,
)

try:
    from .schemas import (
        SearchResponse,
        SearchRequest,
        ProductSearchResult,
        ProductIngestItem,
        IndexResult,
        IndexResponse,
        DeleteProductResponse,
    )
except ImportError:
    from schemas import (
        SearchResponse,
        SearchRequest,
        ProductSearchResult,
        ProductIngestItem,
        IndexResult,
        IndexResponse,
        DeleteProductResponse,
    )

logger = logging.getLogger(__name__)


def _safe_float(val, default=None):
    """Safely convert strings/numbers to float without crashing on empty strings."""
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


class SearchService:
    """
    Centralized, high-performance Search Service layer.
    Mirrors the exact search pipeline from the dashboard (app.py)
    to guarantee identical results across UI and API.
    """

    _instance: Optional["SearchService"] = None

    def __init__(self, os_client=None, mongo_col=None):
        self.os_client = os_client or get_opensearch_client()
        try:
            self.mongo_col = mongo_col if mongo_col is not None else get_mongo_collection()
        except Exception as e:
            logger.warning(f"MongoDB collection initialization deferred: {e}")
            self.mongo_col = None

        self.index_name = OPENSEARCH_INDEX
        self.target_sid_set = {str(s) for s in TARGET_STORE_IDS}.union({int(s) for s in TARGET_STORE_IDS})

        # Cache taxonomy and accessory vocabulary
        self.taxonomy: Dict[str, Any] = {}
        self.taxonomy_index: List[Dict[str, Any]] = []
        self.core_device_subcats: set = set()
        self.dynamic_accessory_keywords: set = set()
        self._init_metadata()

    def _init_metadata(self):
        """Warm up taxonomy and statistical accessory vocabulary from OpenSearch."""
        try:
            self.taxonomy, self.taxonomy_index = build_taxonomy(self.os_client, self.index_name)
            self.dynamic_accessory_keywords = set(DYNAMIC_ACCESSORY_KEYWORDS)
        except Exception as e:
            logger.error(f"Failed to load taxonomy: {e}")
            self.taxonomy, self.taxonomy_index = {}, []
            self.dynamic_accessory_keywords = set()

    @classmethod
    def get_instance(cls) -> "SearchService":
        """Singleton accessor for re-use across FastAPI and Streamlit."""
        if cls._instance is None:
            cls._instance = SearchService()
        return cls._instance

    def search(
        self,
        query: str,
        page: int = 1,
        limit: int = 20,
        sort_by: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        force_verbatim: bool = False,
        store_ids: Optional[List[int]] = None,
        include_products: bool = False,
        fetch_mongo_details: bool = True,
    ) -> SearchResponse:
        """
        Execute high-performance e-commerce search returning matching product _ids:
        1. Spelling correction check ('Did you mean')
        2. Query normalization & intent classification
        3. OpenSearch execution with category & accessory filtering
        4. Strict target store filtering (TARGET_STORE_IDS)
        5. Returns lightweight list of product _id strings and optional product objects
        """
        raw_query = (query or "").strip()
        search_started = time.perf_counter()
        correction_ms = 0.0
        engine_ms = 0.0
        mongo_stock_ms = 0.0
        if not raw_query:
            return SearchResponse(
                query="",
                total_matches=0,
                results=[],
                products=[] if include_products else None,
            )

        # 1. Spelling correction check (mirrors app.py behavior)
        phase_started = time.perf_counter()
        suggested_query = suggest_correction(self.os_client, raw_query, index_name=self.index_name)
        correction_ms = (time.perf_counter() - phase_started) * 1000
        query_to_run = raw_query if (force_verbatim or not suggested_query) else suggested_query

        # Map sort options to engine expectations
        sort_option = sort_by or "Relevance (Default)"
        if sort_option in ("price_asc", "Price: Low to High"):
            sort_option = "Price: Low to High"
        elif sort_option in ("price_desc", "Price: High to Low"):
            sort_option = "Price: High to Low"
        else:
            sort_option = "Relevance (Default)"

        # 2. Search products in OpenSearch matching app.py parameters
        candidate_multiplier = max(1.0, float(os.getenv("SEARCH_CANDIDATE_MULTIPLIER", "1.5")))
        candidate_limit = max(limit + 30, int(limit * candidate_multiplier))
        phase_started = time.perf_counter()
        res, clean_q, parsed_min_p, parsed_max_p, intent = search_products(
            os_client=self.os_client,
            query=query_to_run,
            limit=candidate_limit,
            taxonomy=self.taxonomy,
            taxonomy_index=self.taxonomy_index,
            selected_subcat=None,
            min_price=min_price,
            max_price=max_price,
            sort_by=sort_option,
            search_mode="Production Engine",
            group_by_same_title=False,
            index_name=self.index_name,
            enable_highlight=False,
            enable_inner_hits=False,
            enable_combos=False,
        )

        hits = res.get("hits", {}).get("hits", [])
        if len(hits) < 3 and any(sep in query_to_run for sep in (",", "(", "[", "|")):
            import re as _re_main
            _short_q = _re_main.split(r'[\(\[\{\|,]', query_to_run, maxsplit=1)[0].strip()
            if _short_q and len(_short_q.split()) >= 2:
                res, clean_q, parsed_min_p, parsed_max_p, intent = search_products(
                    os_client=self.os_client,
                    query=_short_q,
                    limit=candidate_limit,
                    taxonomy=self.taxonomy,
                    taxonomy_index=self.taxonomy_index,
                    selected_subcat=None,
                    min_price=min_price,
                    max_price=max_price,
                    sort_by=sort_option,
                    search_mode="Production Engine",
                    group_by_same_title=False,
                    index_name=self.index_name,
                    enable_highlight=False,
                    enable_inner_hits=False,
                    enable_combos=False,
                )
                hits = res.get("hits", {}).get("hits", [])
        engine_ms = (time.perf_counter() - phase_started) * 1000

        # 3. Filter strictly by TARGET_STORE_IDS and store_ids if provided
        target_sid_set = {int(s) for s in TARGET_STORE_IDS}
        effective_allowed_sids = set(store_ids).intersection(target_sid_set) if store_ids else target_sid_set

        valid_product_ids: List[str] = []
        hit_map: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}

        for hit in hits:
            src = hit.get("_source", {})
            raw_sid = src.get("sid")
            try:
                sid_int = int(raw_sid) if raw_sid is not None else None
            except (ValueError, TypeError):
                sid_int = None

            if sid_int is not None and sid_int not in effective_allowed_sids:
                continue

            pid = str(src.get("product_id") or hit.get("_id", "")).strip()
            if pid and pid not in valid_product_ids:
                valid_product_ids.append(pid)
                hit_map[pid] = (hit, src)

            # Include variants (same_title_products) if present and within target stores
            for sprod in src.get("same_title_products", []):
                s_raw_sid = sprod.get("sid")
                try:
                    s_sid_int = int(s_raw_sid) if s_raw_sid is not None else None
                except (ValueError, TypeError):
                    s_sid_int = None
                if s_sid_int is not None and s_sid_int not in effective_allowed_sids:
                    continue
                spid = str(sprod.get("product_id", "")).strip()
                if spid and spid not in valid_product_ids:
                    valid_product_ids.append(spid)
                    hit_map[spid] = (hit, sprod)

        # Partition primary hits into stock == 1 first, then stock == 0 (preserving matched-score order)
        # The lightweight API path sets fetch_mongo_details=False. Avoid the stock lookup
        # there too; it exists only to reorder products by stock and can block on MongoDB.
        if include_products and fetch_mongo_details and self.mongo_col is not None and valid_product_ids:
            try:
                phase_started = time.perf_counter()
                from bson import ObjectId

                cand_oids = [ObjectId(pid) for pid in valid_product_ids if len(pid) == 24 and all(c in "0123456789abcdefABCDEF" for c in pid)]
                if cand_oids:
                    meta_docs = list(self.mongo_col.find(
                        {"_id": {"$in": cand_oids}},
                        {"stock": 1},
                        max_time_ms=800,
                    ))
                    meta_lookup = {str(d["_id"]): d for d in meta_docs}

                    def _is_in_stock_1(pid: str) -> bool:
                        m = meta_lookup.get(pid)
                        if not m:
                            return True
                        return m.get("stock") in (1, True, "1", None)

                    def _keep_first(pid: str) -> bool:
                        sc = (hit_map.get(pid, ({}, {}))[0].get("_score") or 0.0)
                        return sc >= 50.0 or _is_in_stock_1(pid)

                    in_stock_ids = [pid for pid in valid_product_ids if _keep_first(pid)]
                    out_of_stock_ids = [pid for pid in valid_product_ids if not _keep_first(pid)]
                    valid_product_ids = in_stock_ids + out_of_stock_ids
                mongo_stock_ms = (time.perf_counter() - phase_started) * 1000
            except Exception as e:
                logger.debug(f"in-stock check skipped: {e}")
                mongo_stock_ms = (time.perf_counter() - phase_started) * 1000

        # Backfill up to `limit` using the core product noun(s) AFTER primary stock==1/stock==0 ordering
        if len(valid_product_ids) < limit and len(clean_q.split()) >= 2:
            import re as _re
            _bf_base = _re.split(r'[\(\[\{\|,]|\b(?:with|for|featuring|including)\b', clean_q, maxsplit=1, flags=_re.IGNORECASE)[0].strip() or clean_q
            _bf_ignore = {"the", "a", "an", "in", "on", "of", "for", "with", "and", "or", "to", "by", "from", "set", "item", "items", "pcs", "pc", "pack", "combo", "white", "black", "blue", "red", "green", "grey", "gray", "silver", "gold", "pink", "brown", "each", "plus", "pro", "max", "ultra", "lite", "mini", "neo"}
            _tail_toks = [t for t in _re.findall(r'[a-z0-9]+', _bf_base.lower()) if len(t) >= 2 and t not in _bf_ignore and not any(c.isdigit() for c in t)]
            _tail_toks = [t for i, t in enumerate(_tail_toks) if i == 0 or t != _tail_toks[i - 1]]
            if _tail_toks:
                _bf_q = " ".join(_tail_toks[-2:]) if len(_tail_toks) >= 2 else _tail_toks[-1]
                _bf_dsl_q = {"match_phrase": {"title": {"query": _bf_q, "slop": 1}}} if len(_bf_q.split()) >= 2 else {"match": {"title": _bf_q}}
                try:
                    _bf_res = self.os_client.search(
                        index=self.index_name,
                        body={
                            "size": (limit - len(valid_product_ids)) + 20,
                            "query": _bf_dsl_q,
                            "_source": ["product_id", "title", "price", "mrp", "discount", "brand", "category_name", "subcategory_name", "sub_cat_id", "sid", "url"],
                        },
                    )
                    for _bh in _bf_res.get("hits", {}).get("hits", []):
                        _bsrc = _bh.get("_source", {})
                        _bpid = str(_bsrc.get("product_id") or _bh.get("_id", "")).strip()
                        if _bpid and _bpid not in valid_product_ids:
                            _bh["_score"] = min(_bh.get("_score") or 0.5, 0.5)
                            valid_product_ids.append(_bpid)
                            hit_map[_bpid] = (_bh, _bsrc)
                            if len(valid_product_ids) >= limit:
                                break
                except Exception:
                    pass

        # Move hits missing the query head noun (_head_miss == 1) after backfill hits
        _head_ok = [pid for pid in valid_product_ids if not hit_map.get(pid, ({}, {}))[0].get("_head_miss")]
        _head_bad = [pid for pid in valid_product_ids if hit_map.get(pid, ({}, {}))[0].get("_head_miss")]
        valid_product_ids = _head_ok + _head_bad

        final_ids = valid_product_ids[:limit]

        detailed_products = None
        if include_products and final_ids:
            detailed_products = []
            mongo_docs = {}
            if fetch_mongo_details and self.mongo_col is not None:
                try:
                    mongo_docs = find_mongo_products(self.mongo_col, final_ids, image_url_field=IMAGE_URL_FIELD)
                except Exception as e:
                    logger.warning(f"Error fetching MongoDB documents: {e}")
                    mongo_docs = {}

            for pid in final_ids:
                hit_tuple = hit_map.get(pid)
                hit_obj = hit_tuple[0] if hit_tuple else {}
                src_obj = hit_tuple[1] if hit_tuple else {}
                mdoc = mongo_docs.get(pid, {}) if mongo_docs else {}

                def _cstr(v):
                    if v is None or (isinstance(v, float) and math.isnan(v)):
                        return None
                    s = str(v).strip()
                    return None if not s or s.lower() == "nan" else s

                doc_title = _cstr(mdoc and mdoc.get("title")) or _cstr(src_obj.get("title")) or ""
                doc_price = (mdoc and mdoc.get("price")) if (mdoc and mdoc.get("price") is not None) else src_obj.get("price")
                doc_mrp = (mdoc and mdoc.get("mrp")) if (mdoc and mdoc.get("mrp") is not None) else src_obj.get("mrp")
                doc_brand = _cstr(mdoc and mdoc.get("brand")) or _cstr(src_obj.get("brand"))
                doc_sid = (mdoc and mdoc.get("sid")) if (mdoc and mdoc.get("sid") is not None) else src_obj.get("sid")
                try:
                    doc_sid_int = int(doc_sid) if doc_sid is not None else None
                except (ValueError, TypeError):
                    doc_sid_int = None

                store_label = STORE_DISPLAY_NAMES.get(str(doc_sid_int), "Store") if doc_sid_int else None
                img_url = get_nested_value(mdoc, IMAGE_URL_FIELD) if mdoc else None
                doc_url = (mdoc and mdoc.get("canonical_url")) or src_obj.get("url")

                # Verify live price against active filters
                eff_max = max_price if max_price is not None else parsed_max_p
                eff_min = min_price if min_price is not None else parsed_min_p
                if doc_price is not None and doc_price != "":
                    p_flt = _safe_float(doc_price)
                    if p_flt is not None:
                        if eff_max is not None and p_flt > eff_max:
                            continue
                        if eff_min is not None and p_flt < eff_min:
                            continue

                detailed_products.append(
                    ProductSearchResult(
                        product_id=pid,
                        title=doc_title,
                        price=_safe_float(doc_price),
                        mrp=_safe_float(doc_mrp),
                        discount=_safe_float(src_obj.get("discount")),
                        brand=doc_brand,
                        category_name=src_obj.get("category_name"),
                        subcategory_name=src_obj.get("subcategory_name"),
                        sub_cat_id=str(src_obj.get("sub_cat_id")) if src_obj.get("sub_cat_id") is not None else None,
                        sid=doc_sid_int,
                        store_name=store_label,
                        image_url=img_url,
                        url=doc_url,
                        score=hit_obj.get("_score"),
                        badge=src_obj.get("match_badge"),
                    )
                )

        response = SearchResponse(
            query=raw_query,
            total_matches=len(final_ids),
            results=final_ids,
            products=detailed_products,
        )
        logger.info(
            "search_timing query_len=%d correction_ms=%.1f search_engine_ms=%.1f "
            "mongo_stock_ms=%.1f total_ms=%.1f candidate_limit=%d results=%d",
            len(raw_query),
            correction_ms,
            engine_ms,
            mongo_stock_ms,
            (time.perf_counter() - search_started) * 1000,
            candidate_limit,
            len(final_ids),
        )
        return response

    def index_products(
        self,
        items: List[ProductIngestItem],
        refresh: bool = True,
    ) -> IndexResponse:
        """
        Idempotently indexes a batch of products directly into OpenSearch products-v1.
        Auto-fills category_name and subcategory_name from taxonomy if omitted.
        """
        from opensearchpy import helpers

        if not items:
            return IndexResponse(
                success=True,
                indexed=0,
                failed=0,
                message="No items provided to index.",
                results=[],
            )

        actions = []
        item_results: List[IndexResult] = []

        for item in items:
            pid = str(item.product_id).strip()
            if not pid:
                item_results.append(IndexResult(product_id="unknown", status="failed", error="Missing product_id"))
                continue

            sub_id = str(item.sub_cat_id).strip() if item.sub_cat_id is not None else ""
            cat_name = item.category_name
            sub_name = item.subcategory_name

            # Auto-infer category & subcategory names from taxonomy if missing
            if sub_id and sub_id in self.taxonomy:
                t_meta = self.taxonomy[sub_id]
                if not cat_name:
                    cat_name = t_meta.get("cat_name")
                if not sub_name:
                    sub_name = t_meta.get("sub_cat_name")

            price_val = None
            if item.price is not None:
                try:
                    price_val = float(item.price)
                except (ValueError, TypeError):
                    pass

            doc_source = {
                "product_id": pid,
                "title": item.title.strip(),
                "category": str(item.category).strip() if item.category is not None else "",
                "sub_cat_id": sub_id,
                "subcategory_name": sub_name or "",
                "category_name": cat_name or "",
                "price": price_val,
                "brand": item.brand.strip() if item.brand else None,
            }
            if item.sid is not None:
                try:
                    doc_source["sid"] = int(item.sid)
                except (ValueError, TypeError):
                    pass

            actions.append({
                "_op_type": "index",
                "_index": self.index_name,
                "_id": pid,
                "_source": doc_source,
            })

        indexed_count = 0
        failed_count = 0

        try:
            for ok, resp in helpers.streaming_bulk(
                self.os_client,
                actions,
                chunk_size=500,
                raise_on_error=False,
                raise_on_exception=False,
                refresh=refresh,
            ):
                if ok:
                    info = resp.get("index", {})
                    p_id = info.get("_id", "unknown")
                    item_results.append(IndexResult(product_id=p_id, status="indexed"))
                    indexed_count += 1
                else:
                    info = resp.get("index", {})
                    p_id = info.get("_id", "unknown")
                    err = str(info.get("error", "Unknown error"))
                    item_results.append(IndexResult(product_id=p_id, status="failed", error=err))
                    failed_count += 1
        except Exception as e:
            logger.error(f"Bulk indexing exception: {e}")
            return IndexResponse(
                success=False,
                indexed=indexed_count,
                failed=len(actions) - indexed_count,
                message=f"Indexing failed: {e}",
                results=item_results,
            )

        return IndexResponse(
            success=failed_count == 0,
            indexed=indexed_count,
            failed=failed_count,
            message=f"Successfully indexed {indexed_count} product(s). {failed_count} failed.",
            results=item_results,
        )

    def delete_product(self, product_id: str, refresh: bool = True) -> DeleteProductResponse:
        """Deletes a product by product_id from OpenSearch products-v1."""
        pid = str(product_id).strip()
        if not pid:
            return DeleteProductResponse(
                product_id=product_id,
                success=False,
                message="Invalid product_id",
            )

        try:
            res = self.os_client.delete(
                index=self.index_name,
                id=pid,
                refresh=refresh,
            )
            result_str = res.get("result", "")
            return DeleteProductResponse(
                product_id=pid,
                success=result_str in ("deleted", "not_found"),
                message=f"Product {result_str}.",
            )
        except Exception as e:
            if "not_found" in str(e).lower() or "404" in str(e):
                return DeleteProductResponse(
                    product_id=pid,
                    success=True,
                    message="Product not found in index (already absent).",
                )
            return DeleteProductResponse(
                product_id=pid,
                success=False,
                message=f"Delete error: {e}",
            )

