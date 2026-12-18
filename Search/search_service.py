import logging
import math
import re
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
from os_cache import CachedSearchClient
from nlp_utils import RE_TOKENS, STOPWORDS, parse_price_intent, get_word_variants

_RE_BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]")
from search_engine import (
    has_all_product_words,
    names_query_model,
    is_accessory_title,
    is_part_for_product,
    title_main_clause,
    _ACC_FILL_WORDS,
    search_products,
    suggest_correction,
    build_taxonomy,
    find_mongo_products,
    get_nested_value,
)

try:
    from .schemas import (
        SearchResponse,
        ProductSearchResult,
        ProductIngestItem,
        IndexResult,
        IndexResponse,
        DeleteProductResponse,
    )
except ImportError:
    from schemas import (
        SearchResponse,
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
        self.os_client = CachedSearchClient(os_client or get_opensearch_client())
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
        self._init_metadata()

    def _init_metadata(self):
        """Warm up taxonomy and statistical accessory vocabulary from OpenSearch."""
        try:
            self.taxonomy, self.taxonomy_index = build_taxonomy(self.os_client, self.index_name)
        except Exception as e:
            logger.error(f"Failed to load taxonomy: {e}")
            self.taxonomy, self.taxonomy_index = {}, []

    @classmethod
    def get_instance(cls) -> "SearchService":
        """Singleton accessor for re-use across FastAPI and Streamlit."""
        if cls._instance is None:
            cls._instance = SearchService()
        return cls._instance

    def _title_lookup(self, raw_query: str, allowed_sids, min_price=None, max_price=None, size: int = 30) -> list:
        """For a query that looks like a pasted product title, find listings whose titles closely
        match it as a whole. The engine is tuned for short shopper queries and gets lost in long
        titles ("... (Viper Green, In the Ear)"), or drops their stopwords ("Too Good To Be True").
        Returns [(id, hit)] in score order, or [] when the query is not title-like or nothing fits."""
        toks = RE_TOKENS.findall(raw_query.lower())
        content = [t for t in toks if t not in STOPWORDS]
        title_like = len(toks) >= 6 or (len(toks) >= 3 and len(content) * 2 <= len(toks))
        if not title_like or not content:
            return []
        _, q_min_p, q_max_p = parse_price_intent(raw_query)
        if q_min_p is not None or q_max_p is not None:
            return []  # "sports jacket for men under 500" is a shopper query, not a title
        filters = [{"terms": {"sid": [str(s) for s in allowed_sids]}}]
        if min_price is not None or max_price is not None:
            rng = {}
            if min_price is not None:
                rng["gte"] = float(min_price)
            if max_price is not None:
                rng["lte"] = float(max_price)
            filters.append({"range": {"price": rng}})
        try:
            res = self.os_client.search(index=self.index_name, body={
                "size": size,
                "_source": ["title", "price", "mrp", "discount", "brand", "sub_cat_id", "sid", "url"],
                "query": {"bool": {
                    "should": [
                        {"match_phrase": {"title": {"query": raw_query, "slop": 3, "boost": 5}}},
                        {"match": {"title": {"query": raw_query, "minimum_should_match": "60%"}}},
                    ],
                    "minimum_should_match": 1,
                    "filter": filters,
                }},
            })
        except Exception as e:
            logger.debug(f"title lookup skipped: {e}")
            return []
        hits = res.get("hits", {}).get("hits", [])
        if not hits:
            return []

        q_words = set(content)
        q_is_acc = is_accessory_title(re.split(r"[\(\[\|,]|\bwith\b|\bwithout\b", raw_query.lower(), maxsplit=1)[0])

        def coverage(title):
            t_words = set(RE_TOKENS.findall((title or "").lower()))
            t_text = f" {' '.join(RE_TOKENS.findall((title or '').lower()))} "
            found = sum(1 for w in q_words if w in t_words or w.rstrip("s") in t_words
                        or f" {w} " in t_text)
            return found / len(q_words)

        def head(title):
            # "Galaxy M36 5G Mobile (8GB RAM) | Without Charger" is a phone, not a charger
            return re.split(r"[\(\[\|,]|\bwith\b|\bwithout\b", (title or "").lower(), maxsplit=1)[0]

        # Up to 8 words reads like a shopper query: every word must be in the title, or
        # "kids motorcycle for 2-5 years" picks "Kids School Bags for 2-5 years".
        # Longer queries are pasted titles, which listings word differently ("60 Hrs" vs
        # "upto 60 hours"), so most of the words are enough.
        strict = len(toks) <= 8
        # Numbers and spec codes ("4k", "1080p", "5km") are optional; real words are not,
        # except that 5+ words may miss one ("milton water bottle 1 litre black colour").
        shopping_words = {"offer", "offers", "sale", "deal", "deals", "best", "latest", "new", "original",
                          "cheap", "buy", "online", "price", "prices", "rate", "discount", "lowest"}
        words = [w for w in content if not any(c.isdigit() for c in w) and w not in shopping_words]
        allowed_missing = 1 if len(words) >= 5 else 0

        def has_words(title):
            missing = sum(1 for w in words if not has_all_product_words(title, [w]))
            return missing <= allowed_missing

        out = []
        for h in hits:
            title = h.get("_source", {}).get("title")
            if not q_is_acc and is_accessory_title(head(title)):
                continue  # never promote a cover for a pasted phone title
            ok = has_words(title) if strict else coverage(title) >= 0.65
            if ok:
                out.append((str(h["_id"]), h))
        return out

    @staticmethod
    def _lookup_categories(lookup: list) -> set:
        """Categories of the title-lookup matches: each one that holds at least a quarter of them
        (a book listed under Grocery by one store does not drag Grocery in)."""
        counts = {}
        for _, h in lookup:
            sc = str(h.get("_source", {}).get("sub_cat_id") or "")
            if sc:
                counts[sc] = counts.get(sc, 0) + 1
        total = sum(counts.values())
        return {sc for sc, n in counts.items() if n >= 0.25 * total}

    def _similar_in_categories(self, like_ids: list, cats: set, allowed_sids, exclude: set, size: int) -> list:
        """Products similar to the matched listings (more_like_this on their titles), from the same categories."""
        if not like_ids or not cats or size <= 0:
            return []
        try:
            res = self.os_client.search(index=self.index_name, body={
                "size": size + len(exclude),
                "_source": ["title", "price", "mrp", "discount", "brand", "sub_cat_id", "sid", "url"],
                "query": {"bool": {
                    "must": [{"more_like_this": {
                        "fields": ["title"],
                        "like": [{"_index": self.index_name, "_id": i} for i in like_ids],
                        "min_term_freq": 1, "min_doc_freq": 2, "max_query_terms": 25,
                        "minimum_should_match": "20%",
                    }}],
                    "filter": [
                        {"terms": {"sub_cat_id": sorted(cats)}},
                        {"terms": {"sid": [str(s) for s in allowed_sids]}},
                    ],
                }},
            })
        except Exception as e:
            logger.debug(f"similar-products fill skipped: {e}")
            return []
        out = []
        for h in res.get("hits", {}).get("hits", []):
            hid = str(h["_id"])
            if hid not in exclude:
                out.append((hid, h))
                exclude.add(hid)
            if len(out) >= size:
                break
        return out

    def _fill_with_all_words(self, clean_q: str, intent: dict, ids: list, hit_map: dict, allowed_sids,
                             min_p, max_p, limit: int) -> None:
        """Append listings whose title has every query word (allowed stores and price range), best match
        and most popular first, to `ids` until `limit`. Parts made for the product ("Cover for <query>")
        are left out unless the query itself asks for a part."""
        toks = [t for t in RE_TOKENS.findall((clean_q or "").lower()) if t not in STOPWORDS]
        need = limit - len(ids)
        if not toks or need <= 0:
            return
        must_not = [{"ids": {"values": list(ids)}}] if ids else []
        if (intent or {}).get("intent_type") != "ACCESSORY" and not re.search(r"\b(?:for|with|compatible)\b", clean_q):
            for t in toks[:3]:
                must_not += [
                    {"match_phrase": {"title": f"for {t}"}},
                    {"match_phrase": {"title": f"compatible with {t}"}},
                    {"span_near": {"clauses": [{"span_term": {"title": "works"}}, {"span_term": {"title": "with"}},
                                               {"span_term": {"title": t}}], "slop": 4, "in_order": True}},
                ]
        flt = [{"terms": {"sid": [str(s) for s in allowed_sids]}}]
        rng = {k: v for k, v in (("gte", min_p), ("lte", max_p)) if v is not None}
        if rng:
            flt.append({"range": {"price": rng}})
        try:
            res = self.os_client.search(index=self.index_name, body={
                "size": need + 10,
                "_source": ["title", "price", "mrp", "discount", "brand", "sub_cat_id", "sid", "url"],
                "query": {"function_score": {
                    "query": {"bool": {
                        "must": [{"match": {"title": {"query": " ".join(toks), "operator": "and"}}}],
                        "filter": flt,
                        "must_not": must_not,
                        # the search's own category first ("tablet under 5000": tablets, then pill "tablets")
                        "should": ([{"term": {"sub_cat_id": {"value": str(intent["target_subcat"]), "boost": 50.0}}}]
                                   if (intent or {}).get("target_subcat") else []),
                    }},
                    "field_value_factor": {"field": "popularity", "modifier": "log1p", "missing": 0},
                    "boost_mode": "sum",
                }},
            })
        except Exception as e:
            logger.debug(f"all-words fill skipped: {e}")
            return
        seen = set(ids)
        fill = res.get("hits", {}).get("hits", [])
        # Skins and cases named "<query> Skin" after the listings that are the product (AirPods clones, then
        # AirPods skins); judged on the main clause, so "AirPods Pro with MagSafe Charging Case" is no case.
        _acc = lambda h: is_accessory_title(title_main_clause((h.get("_source", {}).get("title") or "").lower()))
        fill = [h for h in fill if not _acc(h)] + [h for h in fill if _acc(h)]
        # The search's own category first: "tablet under 5000" fills with tablets before pill "tablets".
        _target = str((intent or {}).get("target_subcat") or "")
        if _target:
            _in = lambda h: str(h.get("_source", {}).get("sub_cat_id")) == _target
            fill = [h for h in fill if _in(h)] + [h for h in fill if not _in(h)]
        for h in fill:
            hid = str(h["_id"])
            if hid in seen:
                continue
            h["_score"] = min(h.get("_score") or 0.5, 0.5)
            hit_map[hid] = (h, h.get("_source", {}))
            ids.append(hid)
            seen.add(hid)
            if len(ids) >= limit:
                break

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
                            "_source": ["title", "price", "mrp", "discount", "brand", "sub_cat_id", "sid", "url"],
                        },
                    )
                    # This fill searches only the query's last words ("zenbook duo"), unchecked by the engine.
                    # A part made for the product ("Battery for Zenbook Duo") or a listing without the query's
                    # other words ("LAPPYMIND ... ZenBook DUO Battery" for "asus zenbook duo") goes after the
                    # engine's own results, never above a real product the engine found.
                    # Judged on the product part of the query, as this fill is: "smartwatch for man" ->
                    # smartwatches, whose titles rarely say "man".
                    _q_words = [t for t in RE_TOKENS.findall(_bf_base.lower())
                                if t not in STOPWORDS and not any(c.isdigit() for c in t)]
                    # Accessory words in the listing's own name ("ASUS C41N1827 Battery ZenBook Pro Duo",
                    # "... Zenbook Duo (UX8406) Touch Screen Protector"), unless the query asks for one.
                    _acc_words = (_ACC_FILL_WORDS | {"battery", "batteries", "stylus"}) - {
                        v for t in _q_words for v in (get_word_variants(t) | {t})}
                    _name_words = lambda t: set(RE_TOKENS.findall(title_main_clause(_RE_BRACKETED.sub(" ", t))))
                    for _bh in _bf_res.get("hits", {}).get("hits", []):
                        _bsrc = _bh.get("_source", {})
                        _bpid = str(_bsrc.get("product_id") or _bh.get("_id", "")).strip()
                        if _bpid and _bpid not in valid_product_ids:
                            _bt = (_bsrc.get("title") or "").lower()
                            if (is_part_for_product(_bt, _q_words) or not has_all_product_words(_bt, _q_words)
                                    or _name_words(_bt) & _acc_words):
                                _bh["_svc_weak"] = True
                            _bh["_score"] = min(_bh.get("_score") or 0.5, 0.5)
                            valid_product_ids.append(_bpid)
                            hit_map[_bpid] = (_bh, _bsrc)
                            if len(valid_product_ids) >= limit:
                                break
                except Exception:
                    pass

        # Move hits missing the query head noun (_head_miss == 1) after backfill hits
        # ...but accessory fillers (engine stage 3B) always stay last: "samsung s24" must list
        # Galaxy S24 phones before S24 covers even when the phones were flagged _head_miss.
        _hit = lambda pid: hit_map.get(pid, ({}, {}))[0]
        _acc_fill = [pid for pid in valid_product_ids if _hit(pid).get("_acc_fill")]
        _rest = [pid for pid in valid_product_ids if not _hit(pid).get("_acc_fill")]
        # Extra combos (fetch_product_combos) never get a head-noun check, so they must not count as
        # head matches: "32gb ram" put car stereos ("2GB/32GB RAM & ROM") above every 32GB RAM desktop.
        _extra_combo = lambda pid: bool(_hit(pid).get("_extra_combo"))
        _combos_last = [pid for pid in _rest if _extra_combo(pid)]
        _rest = [pid for pid in _rest if not _extra_combo(pid)]
        _svc_weak = [pid for pid in _rest if _hit(pid).get("_svc_weak")]
        _rest = [pid for pid in _rest if not _hit(pid).get("_svc_weak")]
        _head_ok = [pid for pid in _rest if not _hit(pid).get("_head_miss")]
        _head_bad = [pid for pid in _rest if _hit(pid).get("_head_miss")]
        _rest = _head_ok + _head_bad + _svc_weak + _combos_last
        # Listings outside the query's dominant parent category (engine `_off_group`) go after those inside it.
        _off = lambda pid: _hit(pid).get("_off_group", 0)
        _rest = [pid for pid in _rest if not _off(pid)] + [pid for pid in _rest if _off(pid)]
        if _acc_fill:
            _q_toks = [t for t in RE_TOKENS.findall(clean_q.lower())]
            _src = lambda pid: hit_map.get(pid, ({}, {}))[1]
            _names = lambda pid: names_query_model(_src(pid).get("title"), _q_toks, _src(pid).get("sub_cat_id"), self.taxonomy)
            _full = [pid for pid in _rest if _names(pid)]
            _weak = [pid for pid in _rest if not _names(pid)]
            valid_product_ids = _full + _acc_fill + _weak
        else:
            valid_product_ids = _rest

        # Pasted product titles ("similar products"): listings that closely match the whole title go first.
        if sort_option == "Relevance (Default)":
            lookup = self._title_lookup(raw_query, effective_allowed_sids, min_price, max_price)
            if lookup:
                for _lid, _lhit in lookup:
                    hit_map[_lid] = (_lhit, _lhit.get("_source", {}))
                _lookup_ids = [lid for lid, _ in lookup]
                _seen = set(_lookup_ids)
                # The rest must come from the matched product's category: after the book
                # "Too Good To Be True", other books, not "TRUE Bong" (matched on "true").
                _cats = self._lookup_categories(lookup)
                _sub = lambda pid: str(hit_map.get(pid, ({}, {}))[1].get("sub_cat_id") or "")
                _same_cat = [p for p in valid_product_ids if p not in _seen and _sub(p) in _cats]
                valid_product_ids = _lookup_ids + _same_cat
                if len(valid_product_ids) < limit:
                    _seen.update(_same_cat)
                    for _sid, _shit in self._similar_in_categories(
                            _lookup_ids[:5], _cats, effective_allowed_sids, _seen, limit - len(valid_product_ids)):
                        hit_map[_sid] = (_shit, _shit.get("_source", {}))
                        valid_product_ids.append(_sid)

        # Fill to `limit` with listings that carry every query word, after everything found above.
        # The main query drops titles with accessory words and locks categories; for products that *are*
        # such words ("anycast" is a dongle) or that have few genuine listings ("airpods"), that left
        # 10-30 results where the catalog has hundreds of listings naming the query.
        if len(valid_product_ids) < limit and sort_option == "Relevance (Default)":
            self._fill_with_all_words(clean_q, intent, valid_product_ids, hit_map, effective_allowed_sids,
                                      min_price if min_price is not None else parsed_min_p,
                                      max_price if max_price is not None else parsed_max_p, limit)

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
                        # names are not stored in the index; look them up from sub_cat_id
                        category_name=self.taxonomy.get(str(src_obj.get("sub_cat_id")), {}).get("cat_name"),
                        subcategory_name=self.taxonomy.get(str(src_obj.get("sub_cat_id")), {}).get("sub_cat_name"),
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
        Idempotently indexes a batch of products directly into the OpenSearch index.
        category_name/subcategory_name in the request are accepted but not stored:
        names are looked up from sub_cat_id when results are returned.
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
            if sub_id.endswith(".0"):
                sub_id = sub_id[:-2]

            price_val = None
            if item.price is not None:
                try:
                    price_val = float(item.price)
                except (ValueError, TypeError):
                    pass

            # product_id and category names are not stored: _id is the product id,
            # and names come from the taxonomy by sub_cat_id.
            doc_source = {
                "title": item.title.strip(),
                "category": str(item.category).strip() if item.category is not None else "",
                "sub_cat_id": sub_id,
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

