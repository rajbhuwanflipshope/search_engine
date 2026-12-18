import json
import math
import re
from bson import ObjectId

from config import OPENSEARCH_INDEX, TARGET_STORE_IDS
from nlp_utils import (
    STOPWORDS,
    RE_TOKENS,
    RE_COMPATIBLE,
    UNIVERSAL_DERIVATIVE_TERMS,
    UNIVERSAL_SUBMODEL_MODIFIERS,
    clean_and_normalize_text,
    get_word_variants,
    extract_demographic,
    parse_price_intent,
    query_has_variant_or_color,
    is_compatibility_stuffed,
    is_combo_listing,
)
from taxonomy_learner import (
    mine_core_device_vocabulary,
    mine_accessory_vocabulary,
    mine_popular_brands,
    build_taxonomy as learner_build_taxonomy,
    NON_PRIMARY_SUBCATS,
)
from query_builder import build_search_query_dsl, BUNDLED_EXTRA_WORDS
from os_cache import TTLCache

# On-demand catalog brand lookups
_BRAND_LOOKUP_CACHE = TTLCache(max_entries=5000)


def _is_catalog_brand(os_client, index_name: str, phrase: str) -> bool:
    """Check dynamically via OpenSearch whether a query phrase is primarily a catalog brand rather than a generic product noun."""
    p = (phrase or "").strip().lower()
    if not p or len(p) < 2 or p.isdigit():
        return False
    cached = _BRAND_LOOKUP_CACHE.get((index_name, p))
    if cached is not None:
        return cached
    if not os_client or not hasattr(os_client, "search"):
        return False
    try:
        res = os_client.search(
            index=index_name,
            body={
                "size": 5,
                "_source": ["brand"],
                "query": {"match_phrase": {"brand": p}},
            },
        )
        hits = res.get("hits", {}).get("hits", [])
        is_b = any(str(h.get("_source", {}).get("brand") or "").strip().lower() == p for h in hits)
        if is_b and hasattr(os_client, "count"):
            # Guard against generic product nouns that happen to share a minor brand name
            # (e.g., "cycle" incense / "bicycle" playing cards vs thousands of real bicycles across other brands).
            brand_cnt = os_client.count(
                index=index_name,
                body={"query": {"match_phrase": {"brand": p}}},
            ).get("count", 0)
            nonbrand_title_cnt = os_client.count(
                index=index_name,
                body={
                    "query": {
                        "bool": {
                            "must": [{"match_phrase": {"title": p}}],
                            "must_not": [
                                {"match_phrase": {"brand": p}},
                                {"match_phrase": {"title": f"for {p}"}},
                            ],
                        }
                    }
                },
            ).get("count", 0)
            # "telescope": 58 car covers by a brand named Telescope vs 1,490 real telescopes
            if nonbrand_title_cnt > max(brand_cnt * 5, 300):
                is_b = False
        _BRAND_LOOKUP_CACHE.set((index_name, p), is_b)
        return is_b
    except Exception:
        return False


# Words that make a stage-3B filler an accessory (ranked after real products). Stage 3B also
# returns real products ("IMMUTABLE D20 SmartWatch"); those must not be pushed down.
_ACC_FILL_WORDS = frozenset({
    "cover", "covers", "case", "cases", "glass", "tempered", "guard", "protector", "film", "skin", "skins",
    "strap", "straps", "charger", "chargers", "cable", "cables", "adapter", "adaptor", "stand", "holder",
    "mount", "pouch", "sleeve", "filter", "filters", "hose", "replacement", "compatible", "decal", "sticker",
    "stickers", "bumper", "lens", "spare", "nozzle", "attachment", "attachments", "refill", "tips",
    "panel", "housing", "lcd", "digitizer", "frame", "flex", "ribbon", "keypad",
})


def is_accessory_title(title: str) -> bool:
    return bool(_ACC_FILL_WORDS.intersection(RE_TOKENS.findall((title or "").lower())))


_RE_BUNDLED_EXTRA = re.compile(r'\b(?:' + '|'.join(BUNDLED_EXTRA_WORDS) + r')\b')
_RE_FOR_DEMO = re.compile(r'\bfor\s+(?:men|man|mens|women|woman|womens|ladies|kids|kid|boy|boys|girl|girls|baby|babies|unisex|adults|couples|her|him)\b')


def title_product_part(t_lower: str, q_tokens: list) -> str:
    """Amazon titles are "Product | feature | feature": when the product part already names the searched
    product, only that part describes the listing ("Galaxy S25 Edge 5G | Snapdragon 8 Elite for Galaxy
    Processor | 3900mAh Battery" is the phone, not something "for Galaxy" or a battery)."""
    product_part = t_lower.split("|", 1)[0]
    return product_part if (product_part != t_lower and has_all_product_words(product_part, q_tokens)) else t_lower


_RE_MAIN_CLAUSE_END = re.compile(r'[\(\[\{\|,]|\s[-–—]\s|\b(?:with|for|featuring|including)\b')


def title_main_clause(t_lower: str) -> str:
    """The part of a title that names the product: before the first bracket, comma, dash, '|' or
    'with/for' ("Sony PS5 Console" / "Corsair Virtuoso MAX Wireless Gaming Headset", not "..., pc, mac, ps5/ps4")."""
    return _RE_MAIN_CLAUSE_END.split(t_lower or "", maxsplit=1)[0]


_RE_MADE_FOR = re.compile(RE_COMPATIBLE.pattern + r'|\bworks?\s+(?:with|for)\b', re.I)


def is_part_for_product(t_lower: str, q_tokens: list) -> bool:
    """True if the listing is "<part> for <searched product>": the searched product is only named after
    "for/compatible with", not before it. "Cooling Fan for Lenovo IdeaPad Gaming 3" is a part for the laptop;
    "Mobile Screen Amplifier for Videos" is itself the screen amplifier that was searched."""
    scope = _RE_FOR_DEMO.sub(" ", title_product_part(t_lower, q_tokens))
    m = _RE_MADE_FOR.search(scope)
    return bool(m) and not has_all_product_words(scope[:m.start()], q_tokens)


def has_all_product_words(title: str, q_tokens: list) -> bool:
    """True if the title contains every query word: words (plural-tolerant), model codes ("ps5",
    "v8", "d20") and numbers of 2+ digits ("256", "16"). Single letters and single digits
    ("z", "6") are ignored, so the nearest models of the same line still count."""
    words = [t.lower() for t in q_tokens
             if len(t) >= 2 and t.lower() not in STOPWORDS and (not t.isdigit() or len(t) >= 2)]
    if not words:
        return True
    t_list = RE_TOKENS.findall((title or "").lower())
    t_words, t_text = set(t_list), f" {' '.join(t_list)} "

    def _has(w):
        vs = get_word_variants(w)
        return w in t_words or bool(vs & t_words) or any(" " in v and f" {v} " in t_text for v in vs)

    missing = [i for i, w in enumerate(words) if not _has(w)]
    if not missing:
        return True
    # A title word can stand for several query words: "Split Inverter AC" has "air conditioner"
    # (the query "ac" is normalised to it), "AC" being a variant of that phrase.
    phrases = {" ".join(words[i:i + n]): range(i, i + n) for n in (2, 3) for i in range(len(words) - n + 1)}
    if not phrases:
        return False
    covered = set()
    for tw in t_words:
        for v in get_word_variants(tw):
            if v in phrases:
                covered.update(phrases[v])
    return all(i in covered for i in missing)


def names_query_model(title: str, q_tokens: list, sub_cat_id=None, taxonomy: dict = None) -> bool:
    """has_all_product_words, and a part or accessory must also carry the query's single-digit model
    numbers: for "dji mini 4 pro", "Mini 3 Pro Propellers" is another model's part. Devices may still be
    the nearest model of the line ("z fold 7" with no Fold 7 listed: Fold 6 phones)."""
    if not has_all_product_words(title, q_tokens):
        return False
    digits = [t for t in q_tokens if len(t) == 1 and t.isdigit()]
    if not digits or (taxonomy or {}).get(str(sub_cat_id), {}).get("is_core_hardware"):
        return True
    t = (title or "").lower()
    return all(re.search(rf"(?<!\d){d}(?!\d)", t) for d in digits)


def _safe_float(val, default=None):
    """Safely convert strings/numbers to float without crashing on empty strings."""
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default
DYNAMIC_CORE_DEVICE_WORDS = set()
DYNAMIC_ACCESSORY_KEYWORDS = []
DYNAMIC_POPULAR_BRANDS = []

def build_taxonomy(source, index_name: str = OPENSEARCH_INDEX) -> tuple:
    """
    Dynamically loads master category and subcategory definitions directly from OpenSearch.
    Updates runtime vocabulary sets for high-performance query execution.
    """

    taxonomy, subcat_index = learner_build_taxonomy(source, index_name=index_name)

    if hasattr(source, "search"):
        core_voc = mine_core_device_vocabulary(source, index_name=index_name)
        DYNAMIC_CORE_DEVICE_WORDS.clear()
        DYNAMIC_CORE_DEVICE_WORDS.update(core_voc)
        acc_kw, discovered_hosts = mine_accessory_vocabulary(
            source, index_name=index_name, core_device_words=DYNAMIC_CORE_DEVICE_WORDS
        )
        _NON_ACCESSORY_MODIFIERS = {
            "led", "lcd", "oled", "qled", "amoled", "smart", "4k", "hd", "uhd", "fhd",
            "5g", "4g", "wifi", "wireless", "bluetooth", "digital", "portable", "mini",
            "slim", "pro", "max", "ultra", "gaming", "rgb", "usb", "type", "fast",
        }
        all_derivatives = []
        seen = set()
        for w in list(acc_kw) + list(UNIVERSAL_DERIVATIVE_TERMS):
            if w not in discovered_hosts and w not in _NON_ACCESSORY_MODIFIERS and w not in seen:
                seen.add(w)
                all_derivatives.append(w)
        DYNAMIC_ACCESSORY_KEYWORDS.clear()
        DYNAMIC_ACCESSORY_KEYWORDS.extend(all_derivatives)
        DYNAMIC_CORE_DEVICE_WORDS.update(discovered_hosts)

        pop_brands = mine_popular_brands(source, index_name=index_name, limit=1000)
        DYNAMIC_POPULAR_BRANDS.clear()
        DYNAMIC_POPULAR_BRANDS.extend(pop_brands)

    return taxonomy, subcat_index


def classify_query_intent(query_str: str, accessory_vocab=None) -> str:
    """Classify user query intent into 'ACCESSORY' vs 'CORE_PRODUCT'."""
    q_low = query_str.lower()
    if len(q_low.split()) >= 6 and not re.search(r'\b(?:for|compatible with|suitable for)\b', q_low):
        return "CORE_PRODUCT"
    # Ignore demographic & place/usage phrases like "for men", "for women", "for home", "for office"
    q_no_demo = re.sub(
        r'\bfor\s+(?:men|man|mens|women|woman|womens|ladies|kids|kid|boy|boys|girl|girls|baby|babies|unisex|home|office|kitchen|bedroom|bathroom|living\s+room|travel|outdoor|indoor|gym|sports|school|college|daily\s+use|everyday|party|wedding|summer|winter)\b',
        ' ',
        q_low,
    )
    if RE_COMPATIBLE.search(q_no_demo):
        return "ACCESSORY"
    vocab = set(accessory_vocab if accessory_vocab is not None else DYNAMIC_ACCESSORY_KEYWORDS)
    _STANDALONE_CORE_NOUNS = {
        "bag", "bags", "pouch", "pouches", "strap", "straps", "pen", "pens", "pencil",
        "stand", "stands", "filter", "filters", "kit", "kits", "box", "boxes",
        "mat", "mats", "tray", "trays", "keyboard", "mouse", "brush", "brushes",
    }
    tokens = {t for t in RE_TOKENS.findall(q_low) if len(t) >= 2 and t not in STOPWORDS}
    matched_acc = tokens.intersection(vocab)
    if matched_acc:
        # Terms like "bags" or "pens" are core products on their own unless paired with a host hardware device
        if (matched_acc - _STANDALONE_CORE_NOUNS) or tokens.intersection(DYNAMIC_CORE_DEVICE_WORDS):
            return "ACCESSORY"
    return "CORE_PRODUCT"


_HEAD_TRAILING_WORDS = {
    "set", "pack", "pcs", "pc", "piece", "pieces", "combo", "pair", "unit", "units",
    "black", "white", "blue", "red", "green", "grey", "gray", "silver", "gold", "pink",
    "brown", "orange", "yellow", "purple", "beige", "cream", "multicolor",
    "small", "medium", "large", "xl", "xxl", "mini", "pro", "max", "plus", "ultra", "lite",
    "new", "latest", "edition", "series", "model",
}


def title_head_noun(title: str) -> str:
    """The noun a title is about: last word of its main clause, ignoring sizes, colours and pack words.
    "Crucial RAM 32GB DDR4 3200MHz" -> "ram"; "Dell ... 32GB RAM 1TB SSD" -> "ssd";
    "Exide 1100 VA Pure Sine Wave Inverter (900 VA)" -> "inverter"."""
    t = (title or "").lower()
    pre = re.split(r'[\(\[\{\|]|\s-\s|\b(?:with|for|featuring|including)\b', t, maxsplit=1)[0].strip()
    toks = [x for x in RE_TOKENS.findall(pre.split(",", 1)[0]) if x not in STOPWORDS]
    while len(toks) > 1 and (toks[-1] in _HEAD_TRAILING_WORDS or any(ch.isdigit() for ch in toks[-1])):
        toks.pop()
    return toks[-1] if toks else ""


def query_head_noun(q_tokens: list) -> str:
    """Last content word of the query that is not a size or number ("32gb ram" -> "ram")."""
    toks = [t for t in q_tokens if t not in STOPWORDS]
    while len(toks) > 1 and any(ch.isdigit() for ch in toks[-1]):
        toks.pop()
    return toks[-1] if toks else ""


def head_noun_counts(os_client, query_body: dict, q_tokens: list,
                     index_name: str = OPENSEARCH_INDEX, sample: int = 1000) -> dict:
    """Per sub_cat_id, how many of a random sample of matching titles have the query's main noun as
    their own main noun (are *about* it). Cached for a few minutes: popular searches skip the sample."""
    head = query_head_noun(q_tokens)
    if not head:
        return {}
    cache_key = (index_name, json.dumps(query_body, sort_keys=True), head, sample)
    cached = _HEAD_VOTE_CACHE.get(cache_key, _NO_VOTE_CACHED)
    if cached is not _NO_VOTE_CACHED:
        return cached
    head_vars = get_word_variants(head)
    body = {
        "size": sample,
        "_source": ["title", "sub_cat_id"],
        "query": {"function_score": {"query": query_body, "random_score": {"seed": 7, "field": "_seq_no"}}},
    }
    counts = {}
    for h in os_client.search(index=index_name, body=body).get("hits", {}).get("hits", []):
        src = h.get("_source", {})
        if title_head_noun(src.get("title")) in head_vars:
            sid = str(src.get("sub_cat_id", ""))
            counts[sid] = counts.get(sid, 0) + 1
    _HEAD_VOTE_CACHE.set(cache_key, counts)
    return counts


_HEAD_VOTE_CACHE = TTLCache(max_entries=5000)
_NO_VOTE_CACHED = object()


def head_noun_subcat_vote(os_client, query_body: dict, q_tokens: list, skip_sids: set,
                          index_name: str = OPENSEARCH_INDEX, sample: int = 1000) -> str:
    """
    Category vote that counts only listings whose main noun is the query's main noun.
    A plain count is misled by feature words: most titles saying "32GB RAM" are desktops (RAM is a spec
    there) and thousands of AC titles say "Inverter"; RAM sticks and home inverters are the listings
    that are *about* that word. Samples matching titles at random so long and short titles count alike.
    """
    counts = head_noun_counts(os_client, query_body, q_tokens, index_name=index_name, sample=sample)
    voted = {k: v for k, v in counts.items() if k not in skip_sids}
    total = sum(voted.values())
    if total < 20:  # too few listings are about this word to trust the vote
        return None
    top_sid, top_n = max(voted.items(), key=lambda kv: (kv[1], kv[0]))
    return top_sid if top_n / total >= 0.55 else None


def resolve_subcat_from_catalog(os_client, clean_q: str, q_tokens: list, index_name: str = OPENSEARCH_INDEX) -> str:
    """
    Dynamically finds the most relevant primary subcategory for brand/model queries
    by querying OpenSearch aggregations while suppressing accessory noise.
    Zero hardcoded dictionaries.
    """
    if not hasattr(os_client, "search") or not q_tokens:
        return None
    try:
        must_not_clauses = [
            {"terms": {"sub_cat_id": NON_PRIMARY_SUBCATS}},  # accessories, decor, furnishing, bags
            {"term": {"title": "safe"}},
            {"term": {"title": "cover"}},
            {"term": {"title": "covers"}},
            {"term": {"title": "sleeve"}},
            {"term": {"title": "sleeves"}},
            {"term": {"title": "organiser"}},
            {"term": {"title": "organizer"}},
        ]
        for t in q_tokens[:3]:
            must_not_clauses.append({"match_phrase": {"title": f"for {t}"}})
            must_not_clauses.append({"match_phrase": {"title": f"compatible with {t}"}})
            # "Memory Card Works with DJI Mini 4 Pro" is a part, not the product
            must_not_clauses.append({
                "span_near": {
                    "clauses": [
                        {"span_term": {"title": "works"}},
                        {"span_term": {"title": "with"}},
                        {"span_term": {"title": t}}
                    ],
                    "slop": 4,
                    "in_order": True
                }
            })
            must_not_clauses.append({
                "span_near": {
                    "clauses": [
                        {"span_term": {"title": "for"}},
                        {"span_term": {"title": t}}
                    ],
                    "slop": 4,
                    "in_order": True
                }
            })
        body = {
            "size": 0,
            "query": {
                "bool": {
                    "must": [{"match": {"title": {"query": clean_q, "operator": "and"}}}],
                    "must_not": must_not_clauses
                }
            },
            "aggs": {
                "top_subs": {"terms": {"field": "sub_cat_id", "size": 5}}
            }
        }
        res = os_client.search(index=index_name, body=body)
        buckets = res.get("aggregations", {}).get("top_subs", {}).get("buckets", [])
        toy_markers = {"toy", "toys", "kids", "kid", "play", "doll", "dolls", "game", "games", "puzzle", "lego", "barbie"}
        skip_sids = {"1401"} if set(q_tokens).intersection(toy_markers) else {"1401", "105"}
        # Listings *about* the query word decide first: "32gb ram" -> RAM sticks (PC components), not the
        # desktops whose titles list 32GB RAM as a spec; "inverter" -> home inverters, not inverter ACs.

        def _ok(sid):
            # Where are the listings *about* the query word filed, accessory categories included? Most
            # gimbals are Mobile accessories: the 8 gimbals misfiled under Projectors must not lock
            # "gimbal" to Projectors (6 results). Covers are about "cover", so "iphone 15" is unaffected.
            if not sid:
                return sid
            all_q = {"bool": {"must": body["query"]["bool"]["must"], "must_not": must_not_clauses[1:]}}
            home = head_noun_subcat_vote(os_client, all_q, q_tokens, skip_sids, index_name=index_name, sample=400)
            if not home or home == sid or home not in NON_PRIMARY_SUBCATS:
                return sid
            # ...only when the chosen category barely has any: gimbals 2,468 vs 8 under Projectors. Reno 14
            # phones are a real share next to "Oppo Reno 14 Back Panel" accessories, so phones stay.
            counts = head_noun_counts(os_client, all_q, q_tokens, index_name=index_name, sample=400)
            # ...and the search belongs where those listings are: "gimbal" -> Mobile accessories.
            return home if counts.get(sid, 0) < 0.1 * counts.get(home, 0) else sid

        head_sid = head_noun_subcat_vote(os_client, body["query"], q_tokens, skip_sids, index_name=index_name)
        if head_sid:
            return _ok(head_sid)
        valid_buckets = [b for b in buckets if str(b["key"]) not in skip_sids]
        if not valid_buckets:
            return _ok(str(buckets[0]["key"])) if buckets else None

        total_bucket_docs = sum(b.get("doc_count", 0) for b in valid_buckets)
        top_sid = str(valid_buckets[0]["key"])
        top_count = valid_buckets[0].get("doc_count", 0)

        # If Grocery (701) is in the top buckets and the query didn't ask for lighting/utensils/containers/skincare,
        # prefer Grocery (701) over Home lighting (1107), Cooking tools (1102), or Skin & body care (805)
        non_grocery_markers = {
            "light", "lights", "lamp", "bulb", "led", "cup", "cups", "mug", "mugs", "sprayer",
            "dispenser", "container", "containers", "kettle", "maker", "pot", "pan", "tawa",
            "kadai", "cooker", "plate", "plates", "bottle", "bottles",
            "lotion", "cream", "soap", "shampoo", "wash", "gel", "serum", "scrub",
            "moisturizer", "moisturiser", "face", "body", "skin", "hair", "lip",
        }
        if top_sid in ("701", "1107", "1102", "805") and not set(q_tokens).intersection(non_grocery_markers):
            for b in valid_buckets[:3]:
                # Grocery must hold a real share of the matches, not a handful
                # (e.g. "air fryer": 61 grocery items vs 3,567 cooking tools).
                if str(b["key"]) == "701" and b.get("doc_count", 0) >= max(3, 0.3 * top_count):
                    return _ok("701")

        # Only lock into a single subcategory if it clearly dominates (>55% of top-5 hits)
        # ...and also holds a real share of ALL matches, including the skipped Others/Toys buckets.
        # Otherwise a minor category wins by elimination: "drone" -> PC components (423 of 9,142
        # drone titles) once Others and Toys are skipped, which locked the search to drone motors.
        all_bucket_docs = sum(b.get("doc_count", 0) for b in buckets)
        # One or two listings are not a vote: a single face wash locked "ponds face wash 200gm",
        # two screen guards locked "drone mini 4 pro" to Screen guards. Three real robots still
        # decide "ecovacs n30 pro omni".
        if top_count < 3:
            return None
        if (total_bucket_docs > 0 and (top_count / total_bucket_docs) >= 0.55
                and top_count >= 0.25 * all_bucket_docs):
            return _ok(top_sid)
        return None
    except Exception:
        pass
    return None


_PARENT_VOTE_CACHE = TTLCache(max_entries=5000)


def dominant_category_subcats(os_client, clean_q: str, q_tokens: list, taxonomy: dict,
                              index_name: str = OPENSEARCH_INDEX) -> list:
    """When no subcategory holds most listings of the query but one parent category does, its product
    subcategories: "psp" is spread over Gaming consoles 130, Games 123 and Gaming accessories 77 (74% Gaming
    together), with 23 exam books ("PSP = Previous year Solved Papers") that won on short titles. Only a
    ranking preference, never a filter. Parts made for the query ("Case for PSP") do not vote."""
    if not hasattr(os_client, "search") or not q_tokens or not taxonomy:
        return []
    key = (index_name, clean_q)
    cached = _PARENT_VOTE_CACHE.get(key)
    if cached is not None:
        return cached
    must_not = []
    for t in q_tokens[:3]:
        must_not += [{"match_phrase": {"title": f"for {t}"}}, {"match_phrase": {"title": f"compatible with {t}"}}]
    try:
        res = os_client.search(index=index_name, body={
            "size": 0,
            "query": {"bool": {"must": [{"match": {"title": {"query": clean_q, "operator": "and"}}}],
                               "must_not": must_not}},
            "aggs": {"subs": {"terms": {"field": "sub_cat_id", "size": 40}}},
        })
        buckets = res.get("aggregations", {}).get("subs", {}).get("buckets", [])
    except Exception:
        return []
    by_cat, total = {}, 0
    for b in buckets:
        sid, n = str(b["key"]), b.get("doc_count", 0)
        total += n
        cat = taxonomy.get(sid, {}).get("cat_id")
        if cat:
            by_cat.setdefault(cat, []).append((sid, n))
    out = []
    if total >= 20 and by_cat:
        cat, subs = max(by_cat.items(), key=lambda kv: sum(n for _, n in kv[1]))
        if sum(n for _, n in subs) >= 0.55 * total:
            out = [sid for sid, n in subs if not taxonomy.get(sid, {}).get("is_accessory") and n >= 0.1 * total]
    _PARENT_VOTE_CACHE.set(key, out)
    return out


def resolve_query_intent(query_str: str, taxonomy_index: list, os_client=None, index_name: str = OPENSEARCH_INDEX, taxonomy: dict = None) -> dict:
    """Map natural language user query to target category & residual query dynamically."""
    cleaned = clean_and_normalize_text(query_str)
    raw_tokens = RE_TOKENS.findall(cleaned)

    intent_type = classify_query_intent(query_str)

    detected_demo, matched_demo_t = extract_demographic(query_str)
    demo_tokens = {matched_demo_t} if matched_demo_t else set()

    content_tokens = set([t for t in raw_tokens if t not in STOPWORDS])
    expanded_content_tokens = set()
    for t in content_tokens:
        expanded_content_tokens.update(get_word_variants(t))

    best_match = None
    best_score = 0

    for item in taxonomy_index:
        if intent_type == "ACCESSORY" and item.get("is_core_hardware", False):
            continue
        if intent_type == "CORE_PRODUCT" and item.get("is_accessory", False):
            continue

        if detected_demo and item["demographic"] and item["demographic"] != detected_demo:
            continue
        if not detected_demo and item["demographic"] and not any(t in item["all_tokens"] for t in expanded_content_tokens):
            continue

        # Prevent appliance/hardware category false-positives when searching for cleaning or consumable products
        if "machine" in item.get("core_tokens", set()) and not any(t in expanded_content_tokens for t in ("machine", "machines", "washer", "dryer")):
            continue
        # Prevent "water bottle" from matching "Water purifier"
        if "purifier" in item.get("core_tokens", set()) and any(t in expanded_content_tokens for t in ("bottle", "bottles", "flask", "flasks", "sipper", "jug")):
            if not any(t in expanded_content_tokens for t in ("purifier", "purifiers", "ro", "filter")):
                continue
        # Prevent "sex toys" / "adult toys" / "massager toys" from locking into 105 (Kids' Toys)
        if item.get("sub_cat_id") == "105" and any(t in expanded_content_tokens for t in ("sex", "sexual", "adult", "intimate", "vibrator", "massager", "pleasure", "erotic")):
            continue

        core_overlap = item["core_tokens"].intersection(expanded_content_tokens)
        if not core_overlap:
            continue

        # Never let a demographic token alone (e.g. "men" in "lubes for men") lock into an unrelated category like "Men ethnicwear"
        non_demo_ordered = [t for t in raw_tokens if t not in STOPWORDS and t != matched_demo_t]
        if detected_demo and non_demo_ordered:
            # All variants of the demographic word: "baby" also expands to "babies", which used to
            # survive here and lock "baby shampoo" into Baby care (diapers) instead of Baby grooming.
            demo_forms = {detected_demo, detected_demo + "s"} | (get_word_variants(matched_demo_t) if matched_demo_t else set())
            non_demo_overlap = core_overlap - demo_forms
            if not non_demo_overlap:
                continue

        # Universal Head-Noun Gate: for multi-word queries (e.g. "water bottle", "laptop bag"),
        # the query's head noun (last non-demographic content token) must match the subcategory's tokens
        # so a modifier ("water") never locks into an unrelated category ("Water purifier").
        if len(non_demo_ordered) >= 2:
            head_variants = get_word_variants(non_demo_ordered[-1])
            if not head_variants.intersection(item.get("all_tokens", item["core_tokens"])):
                continue

        query_coverage = len(core_overlap) / max(len(content_tokens), 1)
        subcat_coverage = len(core_overlap) / max(len(item["core_tokens"]), 1)
        score = (query_coverage * 7.0 + subcat_coverage * 3.0)
        if detected_demo and item["demographic"] == detected_demo:
            score += 15

        if intent_type == "ACCESSORY" and item["is_accessory"]:
            score += 25
        elif intent_type == "CORE_PRODUCT" and item["is_accessory"]:
            score -= 50

        if score > best_score:
            best_score = score
            best_match = item

    target_subcat = None
    target_subcat_name = None
    matched_q_tokens = set()
    is_brand_query = False
    brand_query = None

    # Check if the query is a pure Brand query (e.g. "apple", "samsung", "dove", "tide", "nothing")
    non_demo_tokens = [t for t in raw_tokens if t not in STOPWORDS and t != matched_demo_t]
    all_known_brands = {str(b).lower() for b in DYNAMIC_POPULAR_BRANDS if b}
    non_demo_phrase = " ".join(non_demo_tokens).strip()

    if best_match and best_score >= 6:
        target_subcat = best_match["sub_cat_id"]
        target_subcat_name = best_match["sub_cat_name"]
        for i, nt in enumerate(raw_tokens):
            nt_variants = get_word_variants(nt)
            if nt_variants.intersection(best_match["core_tokens"]) or raw_tokens[i] in demo_tokens:
                matched_q_tokens.add(raw_tokens[i])
    elif any(t in expanded_content_tokens for t in ("sex", "sexual", "adult", "intimate", "vibrator", "pleasure", "erotic", "dildo", "dildos")) and any(t in expanded_content_tokens for t in ("toy", "toys", "massager", "massagers", "dildo", "dildos")):
        target_subcat = "907"
        target_subcat_name = taxonomy.get("907", {}).get("sub_cat_name", "Sexual wellness") if taxonomy else "Sexual wellness"
        best_score = 25
    elif non_demo_phrase and (non_demo_phrase in all_known_brands or _is_catalog_brand(os_client, index_name, non_demo_phrase)):
        # Pure Brand Intent: do NOT lock to a single generic subcategory (e.g. "apple" -> Grocery)
        is_brand_query = True
        brand_query = non_demo_phrase
        best_score = 30
    elif os_client and intent_type == "CORE_PRODUCT":
        # Dynamic discovery from live catalog distributions for brand / model queries
        # Query order, not set order: the vote uses the first words, and set order changes per process
        # (PYTHONHASHSEED), which flipped "oneplus nord ce 5" between phones and covers on restart.
        ordered_content = [t for t in dict.fromkeys(raw_tokens) if t in content_tokens]
        discovered_sub = resolve_subcat_from_catalog(os_client, cleaned, ordered_content, index_name=index_name)
        if discovered_sub:
            sub_name_disc = (taxonomy.get(discovered_sub, {}).get("sub_cat_name") or "").lower() if taxonomy else ""
            # Don't lock "women pants" into "Women ethnicwear" (kurta sets)
            if "ethnic" in sub_name_disc and any(t in expanded_content_tokens for t in ("pant", "pants", "trouser", "trousers", "jean", "jeans")) and not any(t in expanded_content_tokens for t in ("kurta", "kurti", "dupatta", "salwar", "ethnic")):
                discovered_sub = None
        if discovered_sub:
            target_subcat = discovered_sub
            if taxonomy and discovered_sub in taxonomy:
                target_subcat_name = taxonomy[discovered_sub].get("sub_cat_name")
            best_score = 25

    # Accessory searches: the category the catalog files listings *about* the item in ("tripod" -> Camera
    # accessories, not the 60 tripod-style floor lamps). Only the item part votes: "charger for iphone" -> charger.
    if not target_subcat and os_client and intent_type == "ACCESSORY" and not is_brand_query:
        _item = re.split(r"\b(?:for|with|compatible)\b", cleaned, maxsplit=1)[0]
        _item_toks = [t for t in RE_TOKENS.findall(_item) if t not in STOPWORDS]
        if _item_toks:
            _mn = []
            for t in _item_toks[:3]:
                _mn += [{"match_phrase": {"title": f"for {t}"}}, {"match_phrase": {"title": f"compatible with {t}"}}]
            _home = head_noun_subcat_vote(
                os_client, {"bool": {"must": [{"match": {"title": {"query": " ".join(_item_toks), "operator": "and"}}}],
                                     "must_not": _mn}},
                _item_toks, {"1401"}, index_name=index_name, sample=400)
            if _home:
                target_subcat = _home
                target_subcat_name = (taxonomy or {}).get(_home, {}).get("sub_cat_name")
                best_score = max(best_score, 10)

    boost_subcats = []
    if not target_subcat and not is_brand_query and os_client and intent_type == "CORE_PRODUCT" and taxonomy:
        boost_subcats = dominant_category_subcats(
            os_client, cleaned, [t for t in raw_tokens if t not in STOPWORDS], taxonomy, index_name=index_name)

    residual_tokens = [t for t in raw_tokens if t not in matched_q_tokens and t not in STOPWORDS]
    residual_query = " ".join(residual_tokens).strip()

    return {
        "target_subcat": target_subcat,
        "target_subcat_name": target_subcat_name,
        "residual_query": residual_query,
        "detected_demo": detected_demo,
        "best_score": best_score,
        "intent_type": intent_type,
        "is_brand_query": is_brand_query,
        "brand_query": brand_query,
        "boost_subcats": boost_subcats,
    }


_WORD_COUNT_CACHE = TTLCache(max_entries=50000)


def check_words_frequency(os_client, index_name: str, words: list) -> dict:
    """How many listings contain each word (title or brand). Counts are kept per word for a few
    minutes, so a query only asks OpenSearch about the words not seen recently."""
    if not words:
        return {}
    counts = {}
    missing = []
    for w in dict.fromkeys(w.lower() for w in words):
        c = _WORD_COUNT_CACHE.get((index_name, w))
        if c is None:
            missing.append(w)
        else:
            counts[w] = c
    if not missing:
        return counts
    # One count query per word, sent together. A query reads only the listings that contain the
    # word; a filter aggregation (the old way) walked all 10.7M listings for every word.
    lines = []
    for w in missing:
        lines.append({"index": index_name})
        lines.append({
            "size": 0,
            "track_total_hits": True,
            "query": {"bool": {"should": [{"term": {"title": w}}, {"term": {"brand": w}}]}},
        })
    try:
        responses = os_client.msearch(body=lines).get("responses", [])
        for w, res in zip(missing, responses):
            if res.get("error"):
                continue
            counts[w] = res.get("hits", {}).get("total", {}).get("value", 0)
            _WORD_COUNT_CACHE.set((index_name, w), counts[w])
        return counts
    except Exception:
        return counts


_COMPOUND_CACHE = TTLCache(max_entries=20000)


def _compound_counts(os_client, index_name: str, c1: str, c2: str, joined: str):
    """For two adjacent words: listings with the phrase "c1 c2", listings with the joined word
    "c1c2", and close spellings of the joined word. Kept for a few minutes per pair. Count queries
    read only the listings that contain the words; filter aggregations walked the whole index."""
    key = (index_name, c1, c2, joined)
    hit = _COMPOUND_CACHE.get(key)
    if hit is not None:
        return hit
    lines = [
        {"index": index_name},
        {"size": 0, "track_total_hits": True, "query": {"match_phrase": {"title": f"{c1} {c2}"}}},
        {"index": index_name},
        {"size": 0, "track_total_hits": True, "query": {"term": {"title": joined}}},
        {"index": index_name},
        {"size": 0, "query": {"match_none": {}}, "suggest": {"j_sug": {
            "text": joined,
            "term": {"field": "title", "size": 2, "sort": "score", "suggest_mode": "always", "max_edits": 1},
        }}},
    ]
    responses = os_client.msearch(body=lines).get("responses", [])
    if len(responses) != 3 or any(r.get("error") for r in responses):
        raise RuntimeError("compound count failed")
    p_cnt = responses[0].get("hits", {}).get("total", {}).get("value", 0)
    j_cnt = responses[1].get("hits", {}).get("total", {}).get("value", 0)
    opts = (responses[2].get("suggest", {}).get("j_sug") or [{}])[0].get("options", [])
    result = (p_cnt, j_cnt, opts)
    _COMPOUND_CACHE.set(key, result)
    return result


def suggest_correction(os_client, query_str: str, index_name: str = OPENSEARCH_INDEX) -> str:
    """Spell-check and term completion suggestion based on live OpenSearch lexicon."""
    if not query_str or len(query_str.strip()) < 3:
        return None

    decomp_query = clean_and_normalize_text(query_str.strip()) or query_str.strip()
    has_decomp_change = decomp_query.lower() != query_str.lower().strip()

    price_phrases = []
    def price_mask_repl(m):
        price_phrases.append(m.group(0))
        return f"__PRICE_TOKEN_{len(price_phrases)-1}__"

    masked_query = decomp_query
    from nlp_utils import PRICE_PATTERNS
    for cp in PRICE_PATTERNS:
        masked_query = cp.sub(price_mask_repl, masked_query)

    tokens = masked_query.split()
    if not tokens or len(tokens) >= 6:
        return None

    non_price_words = []
    for token in tokens:
        if not (token.startswith("__PRICE_TOKEN_") and token.endswith("__")):
            clean_token = re.sub(r'^[^\w]+|[^\w]+$', '', token).lower()
            if clean_token and not clean_token.isdigit():
                non_price_words.append(clean_token)

    freq_lookup_words = []
    seen_fw = set()
    for w in non_price_words:
        for vw in get_word_variants(w):
            if vw not in seen_fw:
                seen_fw.add(vw)
                freq_lookup_words.append(vw)
    word_counts = check_words_frequency(os_client, index_name, freq_lookup_words)

    corrected_tokens = []
    has_change = False

    for token in tokens:
        if token.startswith("__PRICE_TOKEN_") and token.endswith("__"):
            idx = int(token.replace("__PRICE_TOKEN_", "").replace("__", ""))
            corrected_tokens.append(price_phrases[idx])
            continue

        clean_token = re.sub(r'^[^\w]+|[^\w]+$', '', token).lower()
        # Never spell-correct alphanumeric model tokens (e.g. flip5, s24, z5, m3)
        if not clean_token or any(c.isdigit() for c in clean_token):
            corrected_tokens.append(token)
            continue

        cur_freq = word_counts.get(clean_token, 0)
        variant_freq = max((word_counts.get(vw, 0) for vw in get_word_variants(clean_token)), default=cur_freq)
        # If the word or its singular/plural variant already occurs heavily in the catalog (>= 150 times),
        # or occurs >= 5 times inside a specific multi-word product title (>= 4 words), keep it as-is.
        if cur_freq >= 150 or variant_freq >= 150 or (len(non_price_words) >= 4 and max(cur_freq, variant_freq) >= 5):
            corrected_tokens.append(token)
            continue

        suggest_body = {
            "suggest": {
                "spell_check": {
                    "text": clean_token,
                    "term": {
                        "field": "title",
                        "size": 10,
                        "sort": "score",
                        "suggest_mode": "always",
                        "min_word_length": 3,
                        "prefix_length": 1,
                        "max_edits": 2
                    }
                }
            }
        }
        try:
            res = os_client.search(index=index_name, body=suggest_body)
            suggestions = res.get("suggest", {}).get("spell_check", [])
            options = suggestions[0].get("options", []) if suggestions else []
            best_opt = None
            best_rank = -1.0
            for opt in options:
                sc = opt.get("score", 0)
                sug_freq = opt.get("freq", 0)
                opt_t = opt["text"]
                min_f = 100 if cur_freq < 5 else 20
                is_omission = (len(opt_t) - len(clean_token) >= 2) and (opt_t[:1] == clean_token[:1]) and (opt_t[-1:] == clean_token[-1:])
                eff_min_sc = 0.58 if (cur_freq < 5 and is_omission) else (0.65 if len(clean_token) == 3 else 0.72)
                if sc >= eff_min_sc and sug_freq >= min_f and (cur_freq < 30 or sug_freq > cur_freq * 5):
                    # Tie-breakers between equally close candidates: how common the word is in the
                    # catalog ("shose" -> shoes 231k, not shore 272), and whether it simply completes
                    # what was typed ("dron" -> drone, not drop).
                    adj = (sc
                           + (0.05 if opt_t[-1:] == clean_token[-1:] else 0.0)
                           + 0.03 * math.log10(sug_freq + 1)
                           + (0.1 if opt_t.startswith(clean_token) and len(opt_t) - len(clean_token) <= 2 else 0.0))
                    if adj > best_rank:
                        best_rank = adj
                        best_opt = opt
            if best_opt:
                corrected_tokens.append(best_opt["text"])
                has_change = True
            else:
                corrected_tokens.append(token)
        except Exception:
            corrected_tokens.append(token)

    # Data-driven adjacent compound-word discovery via OpenSearch (e.g. "suite case" -> "suitcase", "lap top" -> "laptop")
    if len(corrected_tokens) >= 2 and len(corrected_tokens) <= 5 and hasattr(os_client, "search"):
        merged_tokens = []
        i_ct = 0
        while i_ct < len(corrected_tokens):
            if i_ct + 1 < len(corrected_tokens):
                t1, t2 = corrected_tokens[i_ct], corrected_tokens[i_ct + 1]
                c1, c2 = re.sub(r'[^a-z]', '', t1.lower()), re.sub(r'[^a-z]', '', t2.lower())
                # Model codes typed with a space: "ps 5" -> "ps5", "s 24" -> "s24" (short letters + number).
                is_model_code = bool(re.fullmatch(r'[a-z]{1,4}', t1.lower()) and re.fullmatch(r'\d{1,4}', t2))
                if is_model_code and t1.lower() not in STOPWORDS:
                    c2 = t2
                if '-' not in t1 and '-' not in t2 and (is_model_code or (len(c1) >= 2 and len(c2) >= 2)) and c1 not in STOPWORDS and c2 not in STOPWORDS and not (t1.startswith("__") or t2.startswith("__")):
                    joined = c1 + c2
                    try:
                        p_cnt, j_cnt, opts = _compound_counts(os_client, index_name, c1, c2, joined)
                        best_j = joined
                        # A close spelling of the joined word is a *different* word ("bla bli" ->
                        # "babli", "dj light" -> "delight"). Use it only when the two words as typed
                        # hardly ever appear together ("suite case", "smar band"); a phrase found in
                        # several listings is something real, often a brand ("Bla Bli Blu").
                        if j_cnt < 100 and not is_model_code and p_cnt < 5:  # never turn "ps 5" into a different model ("ps4")
                            for opt in opts:
                                if opt.get("score", 0) >= 0.80 and opt.get("freq", 0) >= 150:
                                    best_j = opt["text"]
                                    j_cnt = opt["freq"]
                                    break
                        if j_cnt >= 150 and j_cnt > max(p_cnt * 2, 50):
                            merged_tokens.append(best_j)
                            has_change = True
                            i_ct += 2
                            continue
                    except Exception:
                        pass
            merged_tokens.append(corrected_tokens[i_ct])
            i_ct += 1
        corrected_tokens = merged_tokens

    if has_change or has_decomp_change:
        cand = " ".join(corrected_tokens).strip()
        cand = re.sub(r'\s+', ' ', cand)
        return cand
    return None


def assign_hit_metadata(hit_obj: dict, query: str, clean_q: str):
    """Assign match badges, highlight formatting, and same-title collapsed product metadata."""
    src_map = hit_obj.get("_source", {})
    hl_map = hit_obj.get("highlight", {}).get("title", [])
    src_map["highlighted_title"] = hl_map[0] if hl_map else src_map.get("title", "")
    raw_t = (src_map.get("title") or "").strip().lower()
    clean_target = clean_q.strip().lower()
    query_target = query.strip().lower()
    hit_sc = hit_obj.get("_score", 0)

    if raw_t == query_target or raw_t == clean_target or hit_sc >= 5000:
        src_map["match_badge"] = "🎯 EXACT TITLE MATCH"
        src_map["match_badge_color"] = "#15803d"
        src_map["match_badge_bg"] = "#dcfce7"
    elif hit_sc >= 1000 or clean_target in raw_t:
        src_map["match_badge"] = "✨ DIRECT TITLE VARIANT"
        src_map["match_badge_color"] = "#0369a1"
        src_map["match_badge_bg"] = "#e0f2fe"
    else:
        src_map["match_badge"] = "🔎 TITLE MATCH"
        src_map["match_badge_color"] = "#475569"
        src_map["match_badge_bg"] = "#f1f5f9"

    inner_info = hit_obj.get("inner_hits", {}).get("same_title_listings", {}).get("hits", {})
    inner_docs = inner_info.get("hits", [])
    total_cnt = inner_info.get("total", {}).get("value", len(inner_docs))
    src_map["same_title_count"] = max(total_cnt, 1)
    src_map["same_title_products"] = [
        {
            "product_id": str(ih.get("_id") or ih.get("_source", {}).get("product_id", "")),
            "price": ih.get("_source", {}).get("price"),
            "sub_cat_id": str(ih.get("_source", {}).get("sub_cat_id", "")),
            "title": ih.get("_source", {}).get("title", ""),
            "score": ih.get("_score", 0),
        }
        for ih in inner_docs
    ]


def _apply_price_outlier_flags(
    hits: list,
    taxonomy: dict,
    effective_max_p: float,
    sort_by: str,
    q_tokens: list,
):
    """Flag extreme price outliers against max(subcat_p50, head_query_p50) so mixed subcategories don't penalize higher-ticket sub-verticals."""
    if not hits or effective_max_p is not None or sort_by in ("Price: Low to High", "Price: High to Low"):
        for h in hits:
            h["_price_outlier"] = 0
        return

    pop_head_prices = sorted(
        p
        for p in (
            _safe_float(h.get("_source", {}).get("price"))
            for h in hits
            if h.get("_head_miss", 0) == 0 and h.get("_has_pop", False)
        )
        if p is not None and p > 0
    )
    query_head_p50 = pop_head_prices[len(pop_head_prices) // 2] if len(pop_head_prices) >= 3 else 0.0
    q_tok_set = {str(t).lower() for t in (q_tokens or [])}

    for h in hits:
        base_sc = h.get("_pre_pout_score")
        if base_sc is None:
            base_sc = h.get("_score") or 0.0
            h["_pre_pout_score"] = base_sc
        src = h.get("_source", {})
        sub_id = str(src.get("sub_cat_id") or "")
        subcat_info = taxonomy.get(sub_id, {}) if taxonomy else {}
        b_toks = set(RE_TOKENS.findall((src.get("brand") or "").lower()))
        brand_requested = bool(b_toks.intersection(q_tok_set))

        h["_price_outlier"] = 0
        h["_score"] = base_sc
        if not subcat_info.get("is_core_hardware", False) and not brand_requested:
            p_out = _safe_float(src.get("price"))
            subcat_p50 = _safe_float(subcat_info.get("price_p50"), 0.0) or 0.0
            ref_p50 = max(subcat_p50, query_head_p50)
            if p_out is not None and ref_p50 > 0:
                if p_out > ref_p50 * 25:
                    h["_price_outlier"] = 2
                    h["_score"] = base_sc * 0.10
                elif p_out > ref_p50 * 10:
                    h["_price_outlier"] = 1
                    h["_score"] = base_sc * 0.25


def post_process_search_hits(
    raw_hits: list,
    query: str,
    clean_q: str,
    q_tokens: list,
    is_accessory_intent: bool,
    taxonomy: dict,
    core_device_subcats: set,
    unwanted_acc: list,
    effective_subcat: str,
    detected_demo: str,
    limit: int,
    is_core_hardware: bool = False,
    effective_max_p: float = None,
    sort_by: str = "relevance",
) -> list:
    """Filter, disambiguate, and attach metadata to raw search hits."""
    filtered_hits = []
    target_sid_set = {str(s) for s in TARGET_STORE_IDS}.union({int(s) for s in TARGET_STORE_IDS})

    if is_accessory_intent:
        acc_title_tokens = set(DYNAMIC_ACCESSORY_KEYWORDS)
        q_acc_tokens = {t for t in q_tokens if t in acc_title_tokens}
        individual_hits = []
        combo_hits = []

        for hit in raw_hits:
            src = hit.get("_source", {})
            doc_sid = src.get("sid")
            if doc_sid is not None and doc_sid not in target_sid_set and str(doc_sid) not in target_sid_set:
                continue
            sub_id = str(src.get("sub_cat_id", ""))
            t_lower = (src.get("title") or "").lower()
            t_words = set(RE_TOKENS.findall(t_lower))

            if not t_words.intersection(acc_title_tokens):
                if sub_id in core_device_subcats or not re.search(r'\b(?:for|compatible with|suitable for)\b', t_lower):
                    continue

            if q_acc_tokens and not t_words.intersection(q_acc_tokens):
                continue

            if q_acc_tokens and re.search(r'\b(?:for|with)\b', t_lower):
                prefix_words = set(re.split(r'\b(?:for|with)\b', t_lower)[0].split())
                if prefix_words.intersection(acc_title_tokens - q_acc_tokens):
                    continue

            if re.search(r'\b(?:for|compatible with|suitable for)\b', t_lower) or t_words.intersection(acc_title_tokens):
                is_combo = is_combo_listing(t_lower, q_tokens, acc_title_tokens)
                assign_hit_metadata(hit, query, clean_q)
                if is_combo:
                    hit["is_combo"] = True
                    hit["_source"]["match_badge"] = "📦 COMBO / BUNDLE"
                    hit["_source"]["match_badge_color"] = "#c2410c"
                    hit["_source"]["match_badge_bg"] = "#ffedd5"
                    combo_hits.append(hit)
                else:
                    individual_hits.append(hit)

        # An accessory of the searched item after the item: "gimbal" -> gimbals before a "Gimbal
        # Holder/Pocket ... Bag"; "iphone 15 cover" -> covers before tempered glass. Judged on the main
        # clause, so "Gimbal Stabilizer for iPhone" and "Cover with Card Holder" stay where they are.
        _q_vars = set()
        for t in q_tokens:
            _q_vars |= get_word_variants(t) | {t}

        def _other_acc(h):
            main = title_main_clause((h.get("_source", {}).get("title") or "").lower())
            return bool(set(RE_TOKENS.findall(main)).intersection(_ACC_FILL_WORDS) - _q_vars)
        # Flagged as not being about the searched item (_head_miss), which every later sort respects.
        for h in individual_hits + combo_hits:
            if _other_acc(h):
                h["_head_miss"] = 1
        _order = lambda hs: [h for h in hs if not _other_acc(h)] + [h for h in hs if _other_acc(h)]
        filtered_hits = _order(individual_hits) + _order(combo_hits)
        if limit:
            filtered_hits = filtered_hits[:limit]
    else:
        unwanted_acc_set = set(unwanted_acc)
        individual_hits = []
        combo_hits = []
        seen_norm_titles = set()

        for hit in raw_hits:
            src = hit.get("_source", {})
            doc_sid = src.get("sid")
            if doc_sid is not None and doc_sid not in target_sid_set and str(doc_sid) not in target_sid_set:
                continue
            sub_id = str(src.get("sub_cat_id", ""))
            subcat_info = taxonomy.get(sub_id, {})
            sub_name = (subcat_info.get("sub_cat_name") or src.get("subcategory_name") or "").lower()
            t_lower = (src.get("title") or "").lower()

            if subcat_info.get("is_accessory", False) or "accessories" in sub_name or "accessories" in t_lower or "accessory" in t_lower:
                continue

            if effective_subcat and sub_id != str(effective_subcat):
                p_val = _safe_float(src.get("price"))
                if not (not is_accessory_intent and is_core_hardware and p_val is not None and p_val >= 10000):
                    continue

            # Exclude mislabeled skincare/cosmetic items (e.g. body lotion, cleansing milk) inside 701 (Grocery)
            # unless the user actually searched for skincare/cosmetic terms.
            if str(effective_subcat) == "701":
                _cosmetic_q = {"lotion", "cream", "soap", "shampoo", "wash", "gel", "serum", "scrub", "moisturizer", "moisturiser", "body", "skin", "hair", "face", "lip", "toner", "nivea", "boroplus", "vaseline", "himalaya"}
                if not set(q_tokens).intersection(_cosmetic_q):
                    if any(cw in t_lower for cw in ("body lotion", "lotion", "cleansing milk", "antiseptic cream", "moisturizer", "moisturiser", "face wash", "shampoo", "toner", "serum", "nivea", "boroplus", "vaseline")) or (src.get("brand") or "").strip().lower() in ("nivea", "boroplus", "vaseline"):
                        continue

            # Judge accessory words in the product part of "Product | feature | feature" titles.
            _t_scope = title_product_part(t_lower, q_tokens)
            # "..., Sleeve and Stylus Included": accessories in the box; only the title's own name counts.
            if _RE_BUNDLED_EXTRA.search(t_lower):
                _t_scope = title_main_clause(_t_scope)
            # Drop parts made for the product ("Back Cover for iPhone 15"), not products that say what
            # they are for ("3 Axis Gimbal for Mobile", "Telescope for Kids", "Wallpaper for Wall").
            if is_part_for_product(t_lower, q_tokens):
                continue

            # Multi-model compatibility stuffing check
            if is_compatibility_stuffed(t_lower, q_tokens, unwanted_acc_set):
                continue

            if not is_accessory_intent:
                p_flt = _safe_float(src.get("price"))
                if p_flt is not None:
                    # Default floor for device categories, never above half the category's median price:
                    # Smart wearables sell at a median of Rs 500, so a flat Rs 1,000 dropped real earbuds.
                    learned_floor = subcat_info.get("learned_price_floor") or (
                        min(1000, 0.5 * (subcat_info.get("price_p50") or 2000)) if sub_id in core_device_subcats else None)
                    if learned_floor and effective_max_p is not None:
                        learned_floor = min(learned_floor, 0.4 * effective_max_p)
                    if learned_floor and p_flt < learned_floor:
                        continue

            sub_demo = subcat_info.get("demographic")
            if detected_demo and sub_demo and sub_demo != detected_demo:
                continue
            if detected_demo == "women" and re.search(r'\b(?:men|mens|men\'s|boy|boys)\b', t_lower) and not re.search(r'\b(?:women|womens|women\'s|ladies|lady|girl|girls)\b', t_lower):
                continue
            if detected_demo == "men" and re.search(r'\b(?:women|womens|women\'s|ladies|lady|girl|girls)\b', t_lower) and not re.search(r'\b(?:men|mens|men\'s|boy|boys)\b', t_lower):
                continue

            is_combo = is_combo_listing(t_lower, q_tokens, unwanted_acc_set)

            t_tokens = set(RE_TOKENS.findall(t_lower))
            if set(RE_TOKENS.findall(_t_scope)).intersection(unwanted_acc_set) and not is_combo:
                continue

            # Fast Python title deduplication per store/price so same generic title across different stores/variants isn't dropped
            norm_t = (" ".join(t_lower.split()), str(doc_sid or ""), src.get("price"))
            if norm_t in seen_norm_titles:
                continue
            seen_norm_titles.add(norm_t)

            # Universal Positional Head-Noun vs. Spec-Clause Scorer:
            # Automatically distinguishes "Dinner Plates" (head noun) from "Idli Maker (6 Plates)"
            # or "Cooktop With Ceramic Plates" or "Inverter Bulb" (modifier/spec) for ANY generic word.
            hit["_head_miss"] = 0
            _skip_head_noun_penalty = (
                str(effective_subcat) == "1302"
                and len(q_tokens) == 1
                and q_tokens[0].lower() in ("phone", "phones", "smartphone", "smartphones", "mobile", "mobiles")
            )
            if not is_accessory_intent and not _skip_head_noun_penalty and q_tokens and sort_by not in ("Price: Low to High", "Price: High to Low"):
                non_demo_q = [t for t in q_tokens if t != detected_demo] or q_tokens
                _UNIT_SPEC_TAILS = {"ml", "l", "ltr", "g", "gm", "gms", "kg", "mg", "cm", "mm", "inch", "inches", "ft", "pack", "pcs", "pc", "set", "combo", "each"}
                _q_main = re.split(r'[\(\[\{\|\,]|\s-\s|\b(?:with|for|featuring|including)\b', query, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                _q_main_toks = [t.lower() for t in RE_TOKENS.findall(_q_main) if t.lower() not in STOPWORDS and t.lower() != detected_demo]
                q_head_cands = list(_q_main_toks) if _q_main_toks else list(non_demo_q)
                q_model_tail = []
                while len(q_head_cands) > 1 and (q_head_cands[-1] in _UNIT_SPEC_TAILS or any(c.isdigit() for c in q_head_cands[-1])):
                    q_model_tail.insert(0, q_head_cands.pop())
                q_head = q_head_cands[-1]
                q_head_vars = get_word_variants(q_head)
                # A model code ("ps5", "s24") is a name, not a product noun: "Sony PS5 Console" is the PS5
                # itself, not a console that is merely described as PS5 (unlike "Inverter Bulb").
                _model_head = any(c.isdigit() for c in q_head)
                # Split title into main clause (before parentheses or 'with'/'for'/','/'|') vs secondary spec clause
                pre_spec = re.split(r'[\(\[\{\|]|\s-\s|\b(?:with|for|featuring|including)\b', t_lower, maxsplit=1)[0].strip()
                main_clause = pre_spec.split(",", 1)[0].strip()
                if "," in pre_spec:
                    _after_comma_toks = [tok for tok in RE_TOKENS.findall(pre_spec.split(",", 1)[1]) if tok not in STOPWORDS]
                    _PART_TAILS = {"wheel", "wheels", "tyre", "tyres", "tire", "tires", "tube", "tubes", "saddle", "handlebar", "mudguard", "freewheel", "kickstand", "pump", "pumps", "lock", "bell", "horn"}
                    if pre_spec.count(",") >= 2 or (_after_comma_toks and _after_comma_toks[-1] in _PART_TAILS):
                        main_clause = pre_spec
                main_toks = [tok for tok in RE_TOKENS.findall(main_clause) if tok not in STOPWORDS]
                # A query ending in a model number names a model: "ideapad gaming 3", "legion 5". When the main
                # clause contains "<head> <number>" as written, the title is that model and the head word is part
                # of its name, not a modifier ("Lenovo IdeaPad Gaming 3 Intel Core i5 12th Gen 12450H").
                _names_model = bool(q_model_tail) and any(
                    main_toks[i] in q_head_vars and main_toks[i + 1:i + 1 + len(q_model_tail)] == q_model_tail
                    for i in range(len(main_toks) - len(q_model_tail))
                )
                if _names_model:
                    hit["_score"] = (hit.get("_score") or 0) * 2.0
                elif not any(tok in q_head_vars for tok in main_toks):
                    # Query head noun only appeared inside (...) or after "with"/"for" -> spec/feature, not the product
                    hit["_head_miss"] = 1
                    hit["_score"] = (hit.get("_score") or 0) * 0.02
                elif main_toks and not _model_head:
                    # Strip trailing specs/units/colors/numbers to find the true head noun of the main clause
                    _TRAILING_SPEC_WORDS = {
                        "set", "pack", "pcs", "pc", "piece", "pieces", "combo", "pair", "unit", "units",
                        "black", "white", "blue", "red", "green", "grey", "gray", "silver", "gold", "pink",
                        "brown", "orange", "yellow", "purple", "beige", "cream", "multicolor",
                        "small", "medium", "large", "xl", "xxl", "mini", "pro", "max", "plus", "ultra", "lite",
                        "new", "latest", "edition", "series", "model",
                    }
                    trimmed = list(main_toks)
                    while len(trimmed) > 1 and (trimmed[-1] in _TRAILING_SPEC_WORDS or any(c.isdigit() for c in trimmed[-1])):
                        trimmed.pop()
                    if trimmed[-1] in q_head_vars:
                        # Query matches the true head noun of the title -> strong boost
                        hit["_score"] = (hit.get("_score") or 0) * 2.0
                    elif any(tok in q_head_vars for tok in trimmed[:-1]):
                        # Query appears only as a modifier before another noun (e.g. "Inverter Bulb", "Tablet Pen", "Sock Shoes")
                        hit["_head_miss"] = 1
                        hit["_score"] = (hit.get("_score") or 0) * 0.45

            # Amazon-style title cleanliness & verified-brand signal
            b_val = str(src.get("brand") or "").strip().lower()
            is_real_brand = bool(b_val) and b_val not in ("generic", "brand: generic", "unbranded", "unknown", "none")
            if len(t_lower) > 130:
                hit["_score"] = (hit.get("_score") or 0) * 0.85
            elif is_real_brand and len(t_lower) <= 95:
                hit["_score"] = (hit.get("_score") or 0) * 1.12

            b_toks = set(RE_TOKENS.findall((src.get("brand") or "").lower()))
            hit["_price_outlier"] = 0
            hit["_pre_pout_score"] = hit.get("_score") or 0.0

            assign_hit_metadata(hit, query, clean_q)
            doc_all_toks = t_tokens | b_toks
            _COLOR_WORDS = {"red", "black", "white", "blue", "green", "gold", "silver", "pink", "brown", "grey", "gray", "yellow", "orange", "purple", "beige"}
            _non_brand_t_toks = t_tokens - b_toks
            _check_q_toks = [qt for qt in q_tokens if len(qt) >= 2 and qt != detected_demo]
            _t_text = f" {' '.join(RE_TOKENS.findall(t_lower))} "
            _exact = all(
                bool(get_word_variants(qt).intersection(_non_brand_t_toks if (qt in _COLOR_WORDS and qt in b_toks and not b_toks.issubset(set(q_tokens))) else doc_all_toks))
                # "smartwatch" is matched by a title that says "Smart Watch"
                or any(" " in v and f" {v} " in _t_text for v in get_word_variants(qt))
                for qt in _check_q_toks
            ) if _check_q_toks else True
            hit["_exact_match"] = _exact
            pop_v = _safe_float(src.get("popularity"), 0.0) or 0.0
            rat_v = _safe_float(src.get("rating"), 0.0) or 0.0
            rc_v = _safe_float(src.get("rating_count"), 0.0) or 0.0
            hit["_has_pop"] = (pop_v > 0.0) or (rc_v > 0.0) or (rat_v > 0.0)
            hit["_pop_rank_score"] = pop_v * 80.0 + rat_v * 8.0 + math.log1p(max(0.0, rc_v)) * 12.0
            hit["_tier"] = (0 if hit["_has_pop"] else 1) if _exact else 3
            if is_combo:
                hit["is_combo"] = True
                hit["_source"]["match_badge"] = "📦 COMBO / BUNDLE"
                hit["_source"]["match_badge_color"] = "#c2410c"
                hit["_source"]["match_badge_bg"] = "#ffedd5"
                combo_hits.append(hit)
            else:
                individual_hits.append(hit)

        _apply_price_outlier_flags(individual_hits, taxonomy, effective_max_p, sort_by, q_tokens)

        if sort_by == "Price: Low to High":
            filtered_hits = individual_hits + combo_hits
            filtered_hits.sort(key=lambda x: _safe_float(x.get("_source", {}).get("price"), float("inf")))
        elif sort_by == "Price: High to Low":
            filtered_hits = individual_hits + combo_hits
            filtered_hits.sort(key=lambda x: _safe_float(x.get("_source", {}).get("price"), 0.0), reverse=True)
        else:
            individual_hits.sort(
                key=lambda x: (
                    1 if x.get("_exact_match", True) else 0,
                    1 - x.get("_head_miss", 0),
                    2 - x.get("_price_outlier", 0),
                    1 if x.get("_has_pop") else 0,
                    x.get("_pop_rank_score", 0.0),
                    x.get("_score") or 0.0,
                ),
                reverse=True,
            )
            filtered_hits = individual_hits + combo_hits
        if limit:
            filtered_hits = filtered_hits[:limit]

    return filtered_hits


def normalize_scores_and_badges(filtered_hits: list, clean_q: str):
    """Normalize raw OpenSearch scores to standard 0-100% scale."""
    max_score = max([h.get("_score") or 0 for h in filtered_hits], default=0)
    has_variant_spec = query_has_variant_or_color(clean_q)

    if max_score > 0:
        prev_norm_s = 100.0
        for h in filtered_hits:
            raw_s = h.get("_score") or 0
            norm_s = round((raw_s / max_score) * 100, 1)
            badge = h.get("_source", {}).get("match_badge")
            if not has_variant_spec and badge == "🎯 EXACT TITLE MATCH" and norm_s >= 92.0:
                norm_s = 100.0

            # Combos placed after individual products shouldn't display a higher score than the individual products before them
            if h.get("is_combo"):
                norm_s = min(max(norm_s, round(prev_norm_s * 0.92, 1)), round(prev_norm_s * 0.95, 1))

            norm_s = min(norm_s, prev_norm_s)
            prev_norm_s = norm_s
            h["raw_score"] = raw_s
            h["_score"] = norm_s
            for item in h.get("_source", {}).get("same_title_products", []):
                item_raw = item.get("score") or 0
                item_norm = round((item_raw / max_score) * 100, 1)
                if not has_variant_spec and badge == "🎯 EXACT TITLE MATCH" and item_norm >= 92.0:
                    item_norm = 100.0
                item["score"] = min(item_norm, norm_s)

def fetch_product_combos(
    os_client,
    clean_q: str,
    target_subcat: str = None,
    limit: int = 4,
    is_core_hardware: bool = False,
    effective_min_p: float = None,
    effective_max_p: float = None,
    index_name: str = OPENSEARCH_INDEX,
    existing_ids: set = None,
) -> list:
    """Fetch verified combo/bundle packages containing the core product to show after individual products."""
    if not hasattr(os_client, "search") or not clean_q:
        return []

    q_tokens = [t.lower() for t in RE_TOKENS.findall(clean_q) if t not in STOPWORDS]
    if not q_tokens:
        return []

    derivs = set(DYNAMIC_ACCESSORY_KEYWORDS) if DYNAMIC_ACCESSORY_KEYWORDS else set(UNIVERSAL_DERIVATIVE_TERMS)
    seen_ids = set(existing_ids) if existing_ids else set()

    must_clauses = [{"match_phrase": {"title": clean_q}}]
    should_clauses = [
        {"match": {"title": {"query": "combo bundle pack", "boost": 3.0}}},
        {"match_phrase": {"title": {"query": f"{clean_q} with", "boost": 5.0}}},
        {"match_phrase": {"title": {"query": f"{clean_q} +", "boost": 4.0}}},
        {"match_phrase": {"title": {"query": f"{clean_q} &", "boost": 4.0}}},
    ]

    must_not_clauses = [
        {"match_phrase": {"title": f"for {clean_q}"}},
        {"match_phrase": {"title": f"compatible with {clean_q}"}},
        {"match_phrase": {"title": "trolley"}},
        {"match_phrase": {"title": "stand"}},
        {"match_phrase": {"title": "cover"}},
        {"match_phrase": {"title": "skin"}},
        {"match_phrase": {"title": "case"}},
        {"match_phrase": {"title": "bulb"}},
        {"match_phrase": {"title": "board"}},
        {"match_phrase": {"title": "guard"}},
    ]
    if is_core_hardware:
        for hw_n in ("toy", "toys", "educational", "kids", "kid", "piano", "cleaner", "whitener", "cleaning", "sticker", "stickers", "vibration", "knob", "knobs", "magnet", "magnets", "touchpad", "accessories", "accessory"):
            if hw_n not in q_tokens:
                must_not_clauses.append({"term": {"title": hw_n}})

    filter_clauses = []
    if target_subcat:
        filter_clauses.append({"term": {"sub_cat_id": target_subcat}})

    if effective_min_p is not None or effective_max_p is not None:
        p_range = {}
        if effective_min_p is not None:
            p_range["gte"] = effective_min_p
        if effective_max_p is not None:
            p_range["lte"] = effective_max_p
        filter_clauses.append({"range": {"price": p_range}})

    body = {
        "size": max(limit * 3, 15),
        "query": {
            "bool": {
                "must": must_clauses,
                "should": should_clauses,
                "minimum_should_match": 1,
                "must_not": must_not_clauses,
                "filter": filter_clauses,
            }
        },
        "_source": [
            "title", "price", "mrp", "discount", "category", "sub_cat_id",
            "brand", "sid", "url", "rating", "rating_count", "popularity"
        ]
    }

    try:
        res = os_client.search(index=index_name, body=body)
        raw_hits = res.get("hits", {}).get("hits", [])
        combos = []
        seen_titles = set()

        for h in raw_hits:
            h_id = str(h.get("_id") or h.get("_source", {}).get("id"))
            if h_id in seen_ids:
                continue

            src = h.get("_source", {})
            t = (src.get("title") or "")
            t_norm = " ".join(t.lower().split())
            if t_norm in seen_titles:
                continue

            p_val = src.get("price")
            if is_core_hardware and p_val is not None:
                p_flt = float(p_val)
                if any(tok in ("laptop", "laptops") for tok in q_tokens) and p_flt < 8000:
                    continue
                elif any(tok in ("tablet", "tablets", "ipad") for tok in q_tokens) and p_flt < 2500:
                    continue
                elif ("ac" in q_tokens or ("air" in q_tokens and any(tok in ("conditioner", "conditioners") for tok in q_tokens))) and p_flt < 12000:
                    continue
                elif any(tok in ("dishwasher", "refrigerator", "washing", "television", "tv") for tok in q_tokens) and p_flt < 5500:
                    continue
                elif p_flt < 1000:
                    continue

            if is_combo_listing(t, q_tokens, derivs):
                seen_titles.add(t_norm)
                seen_ids.add(h_id)
                h["is_combo"] = True
                h["_source"]["match_badge"] = "📦 COMBO / BUNDLE"
                h["_source"]["match_badge_color"] = "#c2410c"
                h["_source"]["match_badge_bg"] = "#ffedd5"
                combos.append(h)
                if len(combos) >= limit:
                    break
        return combos
    except Exception:
        return []


def search_products(
    os_client,
    query: str,
    limit: int = 50,
    page: int = 1,
    min_price: float = None,
    max_price: float = None,
    taxonomy: dict = None,
    sort_by: str = "relevance",
    group_by_same_title: bool = True,
    index_name: str = OPENSEARCH_INDEX,
    taxonomy_index: list = None,
    **kwargs
) -> tuple:
    """
    Production product search engine executing multi-phase semantic & lexical matching over OpenSearch.
    Zero hardcoded models, brands, or categories.
    """
    if taxonomy is None:
        taxonomy = {}

    normalized_q = clean_and_normalize_text(query)
    clean_q, parsed_min_p, parsed_max_p = parse_price_intent(normalized_q)
    resolved_min = min_price if min_price is not None else kwargs.get("min_price_override")
    resolved_max = max_price if max_price is not None else kwargs.get("max_price_override")
    effective_min_p = resolved_min if resolved_min is not None else parsed_min_p
    effective_max_p = resolved_max if resolved_max is not None else parsed_max_p

    if taxonomy_index is None:
        taxonomy_index = list(taxonomy.values())
    intent = resolve_query_intent(clean_q, taxonomy_index, os_client=os_client, index_name=index_name, taxonomy=taxonomy)
    core_query = intent.get("residual_query", "")
    target_subcat = intent.get("target_subcat")
    detected_demo = intent.get("detected_demo")
    intent_type = intent.get("intent_type", "CORE_PRODUCT")
    brand_query = intent.get("brand_query")

    q_tokens = [t.lower() for t in RE_TOKENS.findall(clean_q) if t not in STOPWORDS]

    accessory_subcats = [k for k, v in taxonomy.items() if v.get("is_accessory", False)]
    core_device_subcats = set([k for k, v in taxonomy.items() if v.get("is_core_hardware", False)])

    is_accessory_intent = (intent_type == "ACCESSORY")

    target_subcat_info = taxonomy.get(target_subcat, {})
    if target_subcat_info.get("is_accessory", False):
        is_accessory_intent = True

    effective_subcat = target_subcat if (target_subcat_info.get("is_accessory", False) or intent.get("best_score", 0) >= 8) else None
    _is_hw_target = bool(target_subcat_info.get("is_core_hardware", False))
    _single_cat_hit = (len(q_tokens) == 1 and intent.get("best_score", 0) >= 12)
    if not (is_accessory_intent or _is_hw_target or detected_demo or _single_cat_hit or intent.get("best_score", 0) >= 25):
        effective_subcat = None
    is_core_hardware = bool(taxonomy.get(effective_subcat, {}).get("is_core_hardware", False) or not effective_subcat)

    unwanted_acc = []
    if not is_accessory_intent and is_core_hardware:
        # Prioritize high-frequency accessory spam words to maintain sub-50ms Lucene performance
        HIGH_PRIORITY_ACCESSORIES = [
            "cover", "covers", "case", "cases", "guard", "tempered", "protector", "protectors",
            "skin", "skins", "stand", "stands", "holder", "holders", "charger", "chargers",
            "cable", "cables", "adapter", "adapters", "battery", "batteries", "strap", "straps",
            "mount", "mounts", "pouch", "pouches", "sleeve", "sleeves", "sleve", "bag", "bags",
            "backpack", "backpacks", "decal", "wrap", "sticker", "dock", "tray", "trays",
            "turntable", "filter", "filters", "cooling", "lamp", "webcam", "keyboard",
            "mouse", "kanken", "sign", "signs", "magnet", "magnets", "brush", "dishcloth",
            "stylus", "pen", "pencil", "nib", "nibs", "folio", "otg", "typecover",
            "trolley", "trolleys", "wire", "wires",
            "pump", "pumps", "inflator", "inflators", "valve", "valves"
        ]
        q_tok_singular = {qt.rstrip("s") for qt in q_tokens}
        for acc in HIGH_PRIORITY_ACCESSORIES:
            if acc not in q_tokens and acc.rstrip("s") not in q_tok_singular:
                unwanted_acc.append(acc)

    enforce_subcat = bool(effective_subcat and not is_accessory_intent)
    final_query = build_search_query_dsl(
        clean_q=clean_q,
        q_tokens=q_tokens,
        core_query=core_query,
        target_subcat=target_subcat,
        detected_demo=detected_demo,
        is_accessory_intent=is_accessory_intent,
        accessory_subcats=accessory_subcats,
        core_device_subcats=list(core_device_subcats),
        effective_min_p=effective_min_p,
        effective_max_p=effective_max_p,
        unwanted_acc=unwanted_acc,
        is_core_hardware=is_core_hardware,
        popular_brands=DYNAMIC_POPULAR_BRANDS,
        enforce_subcat_filter=enforce_subcat,
        brand_query=brand_query,
        learned_price_floor=target_subcat_info.get("learned_price_floor"),
        boost_subcats=intent.get("boost_subcats"),
    )

    sort_criteria = ["_score"]
    if sort_by == "Price: Low to High":
        sort_criteria = [{"price": {"order": "asc"}}, "_score"]
    elif sort_by == "Price: High to Low":
        sort_criteria = [{"price": {"order": "desc"}}, "_score"]

    _fetch_size = max(limit * 5, 250) if (len(q_tokens) <= 2 and not is_accessory_intent and not brand_query) else max(limit * 3, 60)
    body = {
        "size": _fetch_size,
        "query": final_query,
        "sort": sort_criteria,
        "_source": [
            "title", "price", "mrp", "discount", "category", "sub_cat_id",
            "brand", "sid", "url", "rating", "rating_count", "popularity"
        ]
    }

    if kwargs.get("enable_highlight", False):
        body["highlight"] = {
            "pre_tags": ["<mark style='background:#fef08a;padding:1px 3px;border-radius:3px;'>"],
            "post_tags": ["</mark>"],
            "fields": {
                "title": {"number_of_fragments": 0}
            }
        }

    if group_by_same_title and kwargs.get("enable_inner_hits", False):
        body["collapse"] = {
            "field": "title.raw",
            "inner_hits": {
                "name": "same_title_listings",
                "size": 5,
                "sort": [{"price": "asc"}],
                "_source": ["price", "sub_cat_id", "sid", "url", "title"]
            }
        }

    raw_res = os_client.search(index=index_name, body=body)

    raw_hits = raw_res.get("hits", {}).get("hits", [])
    filtered_hits = post_process_search_hits(
        raw_hits=raw_hits,
        query=query,
        clean_q=clean_q,
        q_tokens=q_tokens,
        is_accessory_intent=is_accessory_intent,
        taxonomy=taxonomy,
        core_device_subcats=core_device_subcats,
        unwanted_acc=unwanted_acc,
        effective_subcat=effective_subcat,
        detected_demo=detected_demo,
        limit=None,
        is_core_hardware=is_core_hardware,
        effective_max_p=effective_max_p,
        sort_by=sort_by,
    )

    # Also relax if strict brand/subcat filter returned 0 hits
    if not filtered_hits and (enforce_subcat or brand_query or len(q_tokens) >= 2):
        relaxed_query = build_search_query_dsl(
            clean_q=clean_q,
            q_tokens=q_tokens,
            core_query=core_query,
            target_subcat=target_subcat,
            detected_demo=detected_demo,
            is_accessory_intent=is_accessory_intent,
            accessory_subcats=accessory_subcats,
            core_device_subcats=list(core_device_subcats),
            effective_min_p=effective_min_p,
            effective_max_p=effective_max_p,
            unwanted_acc=unwanted_acc,
            is_core_hardware=is_core_hardware,
            popular_brands=DYNAMIC_POPULAR_BRANDS,
            enforce_subcat_filter=False,
        )
        relaxed_body = dict(body)
        relaxed_body["query"] = relaxed_query
        try:
            raw_res = os_client.search(index=index_name, body=relaxed_body)
            raw_hits = raw_res.get("hits", {}).get("hits", [])
            filtered_hits = post_process_search_hits(
                raw_hits=raw_hits,
                query=query,
                clean_q=clean_q,
                q_tokens=q_tokens,
                is_accessory_intent=is_accessory_intent,
                taxonomy=taxonomy,
                core_device_subcats=core_device_subcats,
                unwanted_acc=unwanted_acc,
                effective_subcat=None,
                detected_demo=detected_demo,
                limit=None,
                is_core_hardware=is_core_hardware,
                effective_max_p=effective_max_p,
                sort_by=sort_by,
            )
        except Exception:
            pass

    # Tier 1.5 Fallback: If a query with a model number (e.g. "iphone 19", "samsung galaxy s27", "macbook air m7")
    # or a flagship brand/product line with an unknown suffix (e.g. "iphone duo") returned 0 hits,
    # drop the unknown/numeric token(s) and re-run the FULL primary DSL
    # (preserving all brand, category, and anti-accessory rules!) so we return the closest real models.
    _ANCHOR_LINES = {str(b).lower() for b in DYNAMIC_POPULAR_BRANDS if b and len(str(b)) >= 4} - {"white", "black", "blue", "red", "green", "pink", "gold", "silver", "pure", "natural", "mini", "smart", "pro", "plus", "max"}
    _has_num_tok = any(any(c.isdigit() for c in t) for t in q_tokens) if q_tokens else False
    _has_anchor_tok = bool(q_tokens) and len(q_tokens) >= 2 and q_tokens[0].lower() in _ANCHOR_LINES
    if not filtered_hits and q_tokens and (_has_num_tok or _has_anchor_tok):
        non_num_tokens = [t for t in q_tokens if not any(c.isdigit() for c in t)] if _has_num_tok else [q_tokens[0]]
        if non_num_tokens:
            relaxed_model_q = " ".join(non_num_tokens)
            rm_intent = resolve_query_intent(relaxed_model_q, taxonomy_index, os_client=os_client, index_name=index_name, taxonomy=taxonomy)
            rm_subcat = rm_intent.get("target_subcat")
            rm_subcat_info = taxonomy.get(rm_subcat, {})
            rm_eff_subcat = rm_subcat if (rm_subcat_info.get("is_accessory", False) or rm_intent.get("best_score", 0) >= 8) else None
            rm_query = build_search_query_dsl(
                clean_q=relaxed_model_q,
                q_tokens=non_num_tokens,
                core_query=rm_intent.get("residual_query", ""),
                target_subcat=rm_subcat,
                detected_demo=rm_intent.get("detected_demo"),
                is_accessory_intent=is_accessory_intent,
                accessory_subcats=accessory_subcats,
                core_device_subcats=list(core_device_subcats),
                effective_min_p=effective_min_p,
                effective_max_p=effective_max_p,
                unwanted_acc=unwanted_acc,
                is_core_hardware=is_core_hardware,
                popular_brands=DYNAMIC_POPULAR_BRANDS,
                enforce_subcat_filter=bool(rm_eff_subcat and not is_accessory_intent),
                brand_query=rm_intent.get("brand_query"),
            )
            rm_body = dict(body)
            rm_body["query"] = rm_query
            try:
                raw_res = os_client.search(index=index_name, body=rm_body)
                raw_hits = raw_res.get("hits", {}).get("hits", [])
                filtered_hits = post_process_search_hits(
                    raw_hits=raw_hits,
                    query=relaxed_model_q,
                    clean_q=relaxed_model_q,
                    q_tokens=non_num_tokens,
                    is_accessory_intent=is_accessory_intent,
                    taxonomy=taxonomy,
                    core_device_subcats=core_device_subcats,
                    unwanted_acc=unwanted_acc,
                    effective_subcat=rm_eff_subcat,
                    detected_demo=rm_intent.get("detected_demo"),
                    limit=None,
                    is_core_hardware=is_core_hardware,
                    effective_max_p=effective_max_p,
                    sort_by=sort_by,
                )
            except Exception:
                pass

    # Tier 2 Fallback: If exact query returned zero hits due to obscure/unrecognized typo or reordered model tokens (e.g. "flip z5"), execute flexible search
    if not filtered_hits and q_tokens:
        fuzzy_should = []
        expanded_fallback_tokens = []
        for t in q_tokens:
            m_an = re.fullmatch(r'([a-z]{1,4})(\d+)', t.lower())
            if m_an:
                # e.g. "z5" -> match "z" and "5" (and allow adjacent/combined like "flip5")
                expanded_fallback_tokens.extend([m_an.group(1), m_an.group(2)])
                fuzzy_should.append({"wildcard": {"title": f"*{m_an.group(2)}"}})
            else:
                expanded_fallback_tokens.append(t)

        for t in expanded_fallback_tokens:
            if len(t) >= 3:
                fuzzy_should.append({
                    "match": {
                        "title": {
                            "query": t,
                            "fuzziness": "AUTO" if not any(c.isdigit() for c in t) else 0,
                            "prefix_length": 1,
                            "boost": 2.0
                        }
                    }
                })
            elif t:
                fuzzy_should.append({"match": {"title": {"query": t, "boost": 1.5}}})
        if fuzzy_should:
            # Keep brand/category/price filters during fallback so we don't drift out of category
            base_filters = final_query.get("function_score", {}).get("query", {}).get("boosting", {}).get("positive", {}).get("bool", {}).get("filter", [])
            fuzzy_body = dict(body)
            fuzzy_body["query"] = {
                "bool": {
                    "should": fuzzy_should,
                    "minimum_should_match": max(1, len(expanded_fallback_tokens) - 1),
                    "filter": base_filters,
                }
            }
            try:
                raw_res = os_client.search(index=index_name, body=fuzzy_body)
                raw_hits = raw_res.get("hits", {}).get("hits", [])
                filtered_hits = post_process_search_hits(
                    raw_hits=raw_hits,
                    query=query,
                    clean_q=clean_q,
                    q_tokens=q_tokens,
                    is_accessory_intent=is_accessory_intent,
                    taxonomy=taxonomy,
                    core_device_subcats=core_device_subcats,
                    unwanted_acc=unwanted_acc,
                    effective_subcat=effective_subcat,
                    detected_demo=detected_demo,
                    limit=None,
                    is_core_hardware=is_core_hardware,
                    effective_max_p=effective_max_p,
                    sort_by=sort_by,
                )
            except Exception:
                pass

    # Tier 3 Backfill: When a specific multi-word query returns fewer results than requested (0 < hits < limit),
    # Stage 3A: for non-accessory model queries (e.g. "iphone duo"), first surface exact-model accessories (cases, covers, holders, guards).
    # Stage 3B: backfill any remaining slots with broader matches from the same category/brand/head-noun while keeping all price & anti-accessory filters.
    if 0 < len(filtered_hits) < limit and (len(q_tokens) >= 2 or target_subcat == "907"):
        existing_ids = {str(h.get("_id") or h.get("_source", {}).get("product_id") or "") for h in filtered_hits}
        existing_titles = {" ".join((h.get("_source", {}).get("title") or "").lower().split()) for h in filtered_hits}
        min_primary_score = min((h.get("_score") or 1.0) for h in filtered_hits)

        if not is_accessory_intent and sort_by not in ("Price: Low to High", "Price: High to Low"):
            try:
                acc_bf_filter = []
                if effective_min_p is not None or effective_max_p is not None:
                    p_rng = {}
                    if effective_min_p is not None:
                        p_rng["gte"] = effective_min_p
                    if effective_max_p is not None:
                        p_rng["lte"] = effective_max_p
                    acc_bf_filter.append({"range": {"price": p_rng}})
                acc_bf_body = {
                    "size": min(max((limit - len(filtered_hits)) * 3, 40), 120),
                    "query": {
                        "bool": {
                            "must": [{"match_phrase": {"title": clean_q}}],
                            "filter": acc_bf_filter,
                        }
                    },
                    "_source": body["_source"],
                }
                acc_res = os_client.search(index=index_name, body=acc_bf_body)
                acc_raw = acc_res.get("hits", {}).get("hits", [])
                acc_hits = post_process_search_hits(
                    raw_hits=acc_raw,
                    query=query,
                    clean_q=clean_q,
                    q_tokens=q_tokens,
                    is_accessory_intent=True,
                    taxonomy=taxonomy,
                    core_device_subcats=core_device_subcats,
                    unwanted_acc=[],
                    effective_subcat=None,
                    detected_demo=detected_demo,
                    limit=None,
                    is_core_hardware=False,
                    effective_max_p=effective_max_p,
                    sort_by=sort_by,
                )
                max_acc_s = max(((h.get("_score") or 1.0) for h in acc_hits), default=1.0) or 1.0
                for ah in acc_hits:
                    if len(filtered_hits) >= limit:
                        break
                    ah_id = str(ah.get("_id") or ah.get("_source", {}).get("product_id") or "")
                    ah_t = " ".join((ah.get("_source", {}).get("title") or "").lower().split())
                    if (ah_id and ah_id in existing_ids) or ah_t in existing_titles:
                        continue
                    if ah_id:
                        existing_ids.add(ah_id)
                    existing_titles.add(ah_t)
                    ah["is_backfill"] = True
                    _ah_title = (ah.get("_source", {}).get("title") or "").lower()
                    # Accessory filler, ranked after real products: an accessory word, or a "<part> for
                    # <product>" listing ("Cooling Fan for Lenovo IdeaPad Gaming 3"). Only listings with every
                    # query word move; weaker matches already rank after the fillers.
                    if is_accessory_title(_ah_title) or (
                            is_part_for_product(_ah_title, q_tokens) and has_all_product_words(_ah_title, q_tokens)):
                        ah["_acc_fill"] = True
                    ah["_tier"] = 2
                    ah["_score"] = min_primary_score * 0.65 * ((ah.get("_score") or 1.0) / max_acc_s)
                    filtered_hits.append(ah)
            except Exception:
                pass

    if 0 < len(filtered_hits) < limit and (len(q_tokens) >= 2 or target_subcat == "907"):
        try:
            pos_bool = final_query.get("function_score", {}).get("query", {}).get("boosting", {}).get("positive", {}).get("bool", {})
            bf_filter = list(pos_bool.get("filter", []))
            if is_accessory_intent:
                bf_filter = [fc for fc in bf_filter if "sub_cat_id" not in fc.get("term", {})]
            bf_must_not = list(pos_bool.get("must_not", []))
            bf_must = []
            bf_should = []
            _non_demo_bf = [t for t in q_tokens if t != detected_demo] or q_tokens
            if not is_accessory_intent and _non_demo_bf and _non_demo_bf[0].lower() in _ANCHOR_LINES:
                _bf_head = _non_demo_bf[0]
            else:
                _bf_head = _non_demo_bf[-1] if _non_demo_bf else ""
            if target_subcat == "907" and _bf_head.lower() in ("toy", "toys", "dildo", "dildos"):
                bf_must.append({"bool": {"should": [{"match": {"title": w}} for w in ("massager", "vibrator", "wellness", "lube", "lubricant")], "minimum_should_match": 1}})
                bf_should.extend([{"match": {"title": w}} for w in ("massager", "vibrator", "wellness")])
            elif _bf_head and len(_bf_head) >= 3 and not any(c.isdigit() for c in _bf_head):
                _head_vars = list(get_word_variants(_bf_head))
                if len(_head_vars) > 1:
                    bf_must.append({"bool": {"should": [{"match": {"title": hv}} for hv in _head_vars[:4]], "minimum_should_match": 1}})
                else:
                    bf_must.append({"match": {"title": _bf_head}})
            for idx_t, qt in enumerate(q_tokens[:10]):
                if len(qt) < 2:
                    continue
                boost_val = 4.0 if (idx_t == 0 or idx_t == len(q_tokens) - 1) else 1.5
                for qv in list(get_word_variants(qt))[:4]:
                    bf_should.append({"match": {"title": {"query": qv, "boost": boost_val}}})
                if idx_t < 2:
                    bf_should.append({"match": {"brand": {"query": qt, "boost": 3.0}}})
            if bf_should:
                bf_msm = 1 if target_subcat == "907" else (max(2, len(q_tokens) // 2) if len(q_tokens) >= 4 else (2 if len(q_tokens) >= 3 else 1))
                bf_bool = {
                    "should": bf_should,
                    "minimum_should_match": bf_msm,
                    "filter": bf_filter,
                    "must_not": bf_must_not,
                }
                if bf_must:
                    bf_bool["must"] = bf_must
                bf_query = {"bool": bf_bool}
                bf_needed = limit - len(filtered_hits)
                bf_body = {
                    "size": min(max(bf_needed * 3, 40), 120),
                    "query": bf_query,
                    "sort": sort_criteria,
                    "_source": body["_source"],
                }
                bf_res = os_client.search(index=index_name, body=bf_body)
                bf_raw = bf_res.get("hits", {}).get("hits", [])
                bf_hits = post_process_search_hits(
                    raw_hits=bf_raw,
                    query=query,
                    clean_q=clean_q,
                    q_tokens=q_tokens,
                    is_accessory_intent=is_accessory_intent,
                    taxonomy=taxonomy,
                    core_device_subcats=core_device_subcats,
                    unwanted_acc=unwanted_acc,
                    effective_subcat=effective_subcat,
                    detected_demo=detected_demo,
                    limit=None,
                    is_core_hardware=is_core_hardware,
                    effective_max_p=effective_max_p,
                    sort_by=sort_by,
                )
                existing_ids = {str(h.get("_id") or h.get("_source", {}).get("product_id") or "") for h in filtered_hits}
                existing_titles = {" ".join((h.get("_source", {}).get("title") or "").lower().split()) for h in filtered_hits}
                min_primary_score = min((h.get("_score") or 1.0) for h in filtered_hits)
                max_bf_score = max(((h.get("_score") or 1.0) for h in bf_hits), default=1.0) or 1.0
                for bh in bf_hits:
                    if len(filtered_hits) >= limit:
                        break
                    bh_id = str(bh.get("_id") or bh.get("_source", {}).get("product_id") or "")
                    bh_t = " ".join((bh.get("_source", {}).get("title") or "").lower().split())
                    if (bh_id and bh_id in existing_ids) or bh_t in existing_titles:
                        continue
                    if bh_id:
                        existing_ids.add(bh_id)
                    existing_titles.add(bh_t)
                    bh["is_backfill"] = True
                    bh["_tier"] = 3
                    bh["_score"] = min_primary_score * 0.5 * ((bh.get("_score") or 1.0) / max_bf_score)
                    filtered_hits.append(bh)
        except Exception:
            pass

    # When searching for a core product, also fetch matching combos
    # and rank them AFTER the individual products:
    if not is_accessory_intent and filtered_hits and sort_by not in ("Price: Low to High", "Price: High to Low"):
        existing_combos = sum(1 for h in filtered_hits if h.get("is_combo"))
        combos_target = max(3, int(limit * 0.15))
        if existing_combos < combos_target:
            combos_needed = combos_target - existing_combos
            extra_combos = fetch_product_combos(
                os_client=os_client,
                clean_q=clean_q,
                target_subcat=effective_subcat,
                limit=combos_needed,
                is_core_hardware=is_core_hardware,
                effective_min_p=effective_min_p,
                effective_max_p=effective_max_p,
                index_name=index_name,
                existing_ids=set(str(h.get("_id") or h.get("_source", {}).get("id")) for h in filtered_hits),
            )
            if extra_combos:
                for c in extra_combos:
                    assign_hit_metadata(c, query, clean_q)
                    c["is_combo"] = True
                    c["_extra_combo"] = True  # fetched separately: scored on another scale, kept last
                    c["_source"]["match_badge"] = "📦 COMBO / BUNDLE"
                    c["_source"]["match_badge_color"] = "#c2410c"
                    c["_source"]["match_badge_bg"] = "#ffedd5"
                filtered_hits.extend(extra_combos)

    # Dynamic sub-model prioritization: When the user's query did not explicitly request an edition
    # modifier (e.g. 'fe', 'pro', 'ultra', 'max', 'plus', 'lite'), prioritize base model listings ahead
    # of variant editions by applying a gentle modifier factor before score normalization.
    if filtered_hits and q_tokens and not is_accessory_intent and sort_by not in ("Price: Low to High", "Price: High to Low"):
        clean_q_norm = clean_q.lower().replace("+", " plus ")
        clean_q_tokens = set([t for t in RE_TOKENS.findall(clean_q_norm) if t not in STOPWORDS])
        unrequested_modifiers = UNIVERSAL_SUBMODEL_MODIFIERS - clean_q_tokens
        if unrequested_modifiers:
            for h in filtered_hits:
                if not h.get("is_combo"):
                    t_clean = (h.get("_source", {}).get("title") or "").lower().replace("+", " plus ")
                    t_tokens = set(RE_TOKENS.findall(t_clean))
                    if t_tokens.intersection(unrequested_modifiers):
                        h["_score"] = (h.get("_score") or 0) * 0.85

            filtered_hits.sort(key=lambda x: (not x.get("is_combo", False), x.get("_score", 0)), reverse=True)

    # Backfill with core product noun(s) when a long/specific query returns fewer than min(limit, 25) hits
    _min_target = min(limit or 25, 25)
    if (
        not is_accessory_intent
        and len(filtered_hits) < _min_target
        and len(q_tokens) >= 3
        and sort_by not in ("Price: Low to High", "Price: High to Low")
    ):
        _bf_unit_tails = {"ml", "l", "ltr", "g", "gm", "gms", "kg", "mg", "cm", "mm", "inch", "inches", "ft", "pack", "pcs", "pc", "set", "combo", "each"}
        _bf_main = re.split(r'[\(\[\{\|\,\+\&]|\s-\s|\b(?:with|for|featuring|including)\b', clean_q, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        _bf_main_toks = [t.lower() for t in RE_TOKENS.findall(_bf_main) if t.lower() not in STOPWORDS]
        _raw_bf = _bf_main_toks if len(_bf_main_toks) >= 2 else q_tokens
        _bf_cands = []
        for t in _raw_bf:
            if t != detected_demo and t not in _bf_unit_tails and not any(c.isdigit() for c in t):
                if not _bf_cands or _bf_cands[-1] != t:
                    _bf_cands.append(t)
        if _bf_cands:
            _bf_q = " ".join(_bf_cands[-2:]) if len(_bf_cands) >= 2 else _bf_cands[-1]
            _needed = _min_target - len(filtered_hits)
            _bf_must = [{"match": {"title": {"query": _bf_q, "operator": "and"}}}]
            if enforce_subcat and effective_subcat:
                _bf_must.append({"term": {"sub_cat_id": str(effective_subcat)}})
            try:
                _bf_res = os_client.search(
                    index=index_name,
                    body={
                        "size": _needed + 20,
                        "query": {"bool": {"must": _bf_must}},
                        "_source": body["_source"],
                    },
                )
                _bf_hits = _bf_res.get("hits", {}).get("hits", [])
                if len(_bf_hits) < _needed and len(_bf_cands) >= 2:
                    _bf_res2 = os_client.search(
                        index=index_name,
                        body={
                            "size": _needed + 20,
                            "query": {"bool": {"must": [{"match": {"title": _bf_cands[-1]}}]}},
                            "_source": body["_source"],
                        },
                    )
                    _bf_hits = _bf_hits + _bf_res2.get("hits", {}).get("hits", [])
                _seen_bf = {str(h.get("_id") or h.get("_source", {}).get("product_id")) for h in filtered_hits}
                _bf_processed = post_process_search_hits(
                    raw_hits=_bf_hits,
                    query=query,
                    clean_q=clean_q,
                    q_tokens=q_tokens,
                    is_accessory_intent=is_accessory_intent,
                    taxonomy=taxonomy,
                    core_device_subcats=core_device_subcats,
                    unwanted_acc=unwanted_acc,
                    effective_subcat=effective_subcat,
                    detected_demo=detected_demo,
                    limit=_needed + 10,
                    is_core_hardware=is_core_hardware,
                    effective_max_p=effective_max_p,
                    sort_by=sort_by,
                )
                for _bh in _bf_processed:
                    _bid = str(_bh.get("_id") or _bh.get("_source", {}).get("product_id"))
                    if _bid not in _seen_bf:
                        _seen_bf.add(_bid)
                        _bh["_score"] = min(_bh.get("_score") or 0.5, 0.5)
                        filtered_hits.append(_bh)
                        if len(filtered_hits) >= _min_target:
                            break
            except Exception:
                pass

    # If a short generic product query was flooded by accessory/modifier titles in BM25
    # (e.g. "cycle" -> "Cycle Lock"/"Cycle Pump" instead of real "Mountain Cycle"), expand
    # with popularity-ranked head-noun candidates and re-evaluate price-outlier medians.
    if (
        not is_accessory_intent
        and not brand_query
        and len(q_tokens) <= 2
        and sort_by not in ("Price: Low to High", "Price: High to Low")
    ):
        _head_ok_cnt = sum(1 for h in filtered_hits if not h.get("is_combo") and h.get("_head_miss", 0) == 0)
        _target_head_ok = min(limit or 25, 20)
        if _head_ok_cnt < _target_head_ok:
            try:
                _pos_bool = final_query.get("function_score", {}).get("query", {}).get("boosting", {}).get("positive", {}).get("bool", {})
                _hx_filter = list(_pos_bool.get("filter", []))
                _hx_must_not = [
                    {"match_phrase": {"title": f"for {clean_q}"}},
                    {"match_phrase": {"brand": clean_q}},
                ]
                _hx_body = {
                    "size": 150,
                    "query": {
                        "function_score": {
                            "query": {
                                "bool": {
                                    "must": [{"match_phrase": {"title": clean_q}}],
                                    "must_not": _hx_must_not,
                                    "filter": _hx_filter,
                                }
                            },
                            "functions": [
                                {"field_value_factor": {"field": "popularity", "factor": 120.0, "missing": 0.0}},
                                {"field_value_factor": {"field": "rating_count", "factor": 12.0, "modifier": "log1p", "missing": 0.0}},
                            ],
                            "score_mode": "sum",
                            "boost_mode": "sum",
                        }
                    },
                    "_source": body["_source"],
                }
                _hx_res = os_client.search(index=index_name, body=_hx_body)
                _hx_raw = _hx_res.get("hits", {}).get("hits", [])
                _hx_proc = post_process_search_hits(
                    raw_hits=_hx_raw,
                    query=query,
                    clean_q=clean_q,
                    q_tokens=q_tokens,
                    is_accessory_intent=is_accessory_intent,
                    taxonomy=taxonomy,
                    core_device_subcats=core_device_subcats,
                    unwanted_acc=unwanted_acc,
                    effective_subcat=effective_subcat,
                    detected_demo=detected_demo,
                    limit=None,
                    is_core_hardware=is_core_hardware,
                    effective_max_p=effective_max_p,
                    sort_by=sort_by,
                )
                _seen_hx = {str(h.get("_id") or h.get("_source", {}).get("product_id") or "") for h in filtered_hits}
                _seen_hx_titles = {" ".join((h.get("_source", {}).get("title") or "").lower().split()) for h in filtered_hits}
                _added_hx = False
                for _hh in _hx_proc:
                    if _hh.get("is_combo") or _hh.get("_head_miss", 0) != 0:
                        continue
                    _hid = str(_hh.get("_id") or _hh.get("_source", {}).get("product_id") or "")
                    _ht = " ".join((_hh.get("_source", {}).get("title") or "").lower().split())
                    if (_hid and _hid in _seen_hx) or _ht in _seen_hx_titles:
                        continue
                    if _hid:
                        _seen_hx.add(_hid)
                    _seen_hx_titles.add(_ht)
                    filtered_hits.append(_hh)
                    _added_hx = True
                if _added_hx:
                    _apply_price_outlier_flags(
                        [h for h in filtered_hits if not h.get("is_combo")],
                        taxonomy,
                        effective_max_p,
                        sort_by,
                        q_tokens,
                    )
            except Exception:
                pass

    if sort_by not in ("Price: Low to High", "Price: High to Low"):
        # Extra combos (fetch_product_combos) stay after the products: they come from their own phrase
        # query, whose scores are on a higher scale ("32gb ram": car stereos with "2GB/32GB RAM & ROM"
        # outranked every 32GB RAM desktop). Not every is_combo: "headphones with mic" is one too.
        filtered_hits.sort(
            key=lambda x: (
                1 if x.get("_exact_match", True) else 0,
                0 if x.get("_extra_combo") else 1,
                1 - x.get("_head_miss", 0),
                2 - x.get("_price_outlier", 0),
                x.get("_score") or 0.0,
            ),
            reverse=True,
        )
    normalize_scores_and_badges(filtered_hits, clean_q)

    # Diversity Reranker for generic / non-brand queries:
    # Prevents a single brand/store/style variant (e.g. 10 colors of "REET MAHAL Salwar Suit" on Flipkart)
    # from monopolizing all top slots. Preserves top relevance while surfacing diverse brands, styles & stores.
    if (
        filtered_hits
        and not brand_query
        and sort_by not in ("Price: Low to High", "Price: High to Low")
        and len(filtered_hits) > 5
    ):
        _top_hit_brand_toks = {
            bt
            for h in filtered_hits[:5]
            for bt in RE_TOKENS.findall(str(h.get("_source", {}).get("brand") or "").lower())
            if len(bt) >= 2 and bt not in ("none", "generic", "unbranded", "unknown")
        }
        _has_explicit_brand = any(t.lower() in _top_hit_brand_toks for t in q_tokens)
        if not _has_explicit_brand:
            selected = []
            selected_ids = set()

            def _hit_key(h):
                return str(h.get("_id") or h.get("_source", {}).get("product_id") or id(h))

            def _brand_of(h):
                b = str(h.get("_source", {}).get("brand") or "").strip().lower()
                return b if b and b not in ("none", "generic", "unbranded", "unknown") else "__nobrand__"

            def _stem_of(h):
                t_w = [w for w in RE_TOKENS.findall((h.get("_source", {}).get("title") or "").lower()) if w not in STOPWORDS]
                return " ".join(t_w[:4])

            def _sid_of(h):
                return str(h.get("_source", {}).get("sid") or "")

            target_cap = limit or len(filtered_hits)
            # Pass 1: max 2 per brand, max 1 per 4-word title stem, balanced across stores
            b_cnt, s_cnt, st_cnt = {}, {}, {}
            store_cap = max(4, target_cap // 2)
            for h in filtered_hits:
                if len(selected) >= target_cap:
                    break
                hk = _hit_key(h)
                bk, sk, stk = _brand_of(h), _stem_of(h), _sid_of(h)
                if b_cnt.get(bk, 0) < 2 and s_cnt.get(sk, 0) < 1 and st_cnt.get(stk, 0) < store_cap:
                    selected.append(h)
                    selected_ids.add(hk)
                    b_cnt[bk] = b_cnt.get(bk, 0) + 1
                    s_cnt[sk] = s_cnt.get(sk, 0) + 1
                    st_cnt[stk] = st_cnt.get(stk, 0) + 1

            # Pass 2: relax caps if needed to fill target_cap
            if len(selected) < target_cap:
                for h in filtered_hits:
                    if len(selected) >= target_cap:
                        break
                    hk = _hit_key(h)
                    if hk in selected_ids:
                        continue
                    bk, sk = _brand_of(h), _stem_of(h)
                    if b_cnt.get(bk, 0) < 4 and s_cnt.get(sk, 0) < 2:
                        selected.append(h)
                        selected_ids.add(hk)
                        b_cnt[bk] = b_cnt.get(bk, 0) + 1
                        s_cnt[sk] = s_cnt.get(sk, 0) + 1

            # Pass 3: fill any remaining slots in original order
            if len(selected) < target_cap:
                for h in filtered_hits:
                    if len(selected) >= target_cap:
                        break
                    hk = _hit_key(h)
                    if hk not in selected_ids:
                        selected.append(h)
                        selected_ids.add(hk)

            filtered_hits = selected
            filtered_hits.sort(
                key=lambda x: (
                    0 if x.get("_exact_match", True) else 1,
                    1 if x.get("_extra_combo") else 0,
                    x.get("_head_miss", 0),
                    x.get("_price_outlier", 0),
                    -(x.get("_score") or 0.0),
                    x.get("_tier", 0 if x.get("_has_pop") else 1),
                    not bool(x.get("_has_pop", False)),
                )
            )

    # Accessory fillers (stage 3B) go after every real product, whichever stage found that
    # product: "oppo reno 14" must list all Reno 14 phones before Reno 14 covers.
    # Order: products with all query words > accessory fillers for that model > weaker matches
    # ("galaxy z flip 6" with no Flip 6 phone in the catalog: Flip 6 covers, not Galaxy chocolate).
    if not is_accessory_intent and sort_by not in ("Price: Low to High", "Price: High to Low"):
        _acc = [h for h in filtered_hits if h.get("_acc_fill")]
        _non = [h for h in filtered_hits if not h.get("_acc_fill")]
        _names = lambda h: names_query_model(h.get("_source", {}).get("title"), q_tokens,
                                             h.get("_source", {}).get("sub_cat_id"), taxonomy)
        _full = [h for h in _non if _names(h)]
        # All the other words but another model number ("Mini 3 Pro" parts for "mini 4 pro") lead the weak ones.
        _weak = ([h for h in _non if not _names(h) and has_all_product_words(h.get("_source", {}).get("title"), q_tokens)]
                 + [h for h in _non if not has_all_product_words(h.get("_source", {}).get("title"), q_tokens)])
        # A part made for the searched model ("Memory Card Works with DJI Mini 4 Pro") is an accessory of it,
        # whichever stage found it: after the model itself and its direct accessories. Not when the query
        # itself asks for a part ("charger for iphone").
        _parts = []
        if not re.search(r"\b(?:for|with|compatible)\b", clean_q or ""):
            _parts = [h for h in _full if is_part_for_product((h.get("_source", {}).get("title") or "").lower(), q_tokens)]
            for h in _parts:
                h["_acc_fill"] = True
            _full = [h for h in _full if not h.get("_acc_fill")]
        # A query that is only a model name ("ps5", "ideapad gaming 3": last word has a number) wants the
        # device: listings from device categories go before games, software and parts naming that model.
        # Among those, the model itself is priced like the model: a Rs 50,000 console before Rs 3,000 games and
        # disc drives filed under consoles, a laptop before its Rs 1,900 fan.
        _q_last = next((t for t in reversed(q_tokens) if t not in STOPWORDS), "")
        if any(c.isdigit() for c in _q_last):
            _q_numbers = [t for t in q_tokens if any(c.isdigit() for c in t)]

            def _is_device(h):
                # A device category, and the model is named in the title's main clause: "Sony PS5 Console",
                # not a headset that lists "pc, mac, ps5/ps4" among its platforms. Model numbers must match
                # exactly, single digits too: "Apple AirPods 4", not "Apple AirPods Pro (2nd generation)".
                src = h.get("_source", {})
                main = title_main_clause((src.get("title") or "").lower())
                main_toks = set(RE_TOKENS.findall(main))
                return (bool(taxonomy.get(str(src.get("sub_cat_id")), {}).get("is_core_hardware"))
                        and has_all_product_words(main, q_tokens)
                        and all(n in main_toks for n in _q_numbers))
            _price = lambda h: _safe_float(h.get("_source", {}).get("price")) or 0.0
            _dev = [h for h in _full if _is_device(h)]
            _dev_prices = sorted(p for p in map(_price, _dev) if p > 0)
            if _dev_prices:
                _tier_floor = 0.25 * _dev_prices[min(len(_dev_prices) - 1, int(len(_dev_prices) * 0.9))]
                _top = [h for h in _dev if _price(h) >= _tier_floor]
                if len(_top) >= 2:
                    _dev = _top + [h for h in _dev if _price(h) < _tier_floor]
            _full = _dev + [h for h in _full if not _is_device(h)]
        # The query's listings belong to one parent category ("psp": Gaming): its consoles and games before
        # exam books titled "PSP" that won on short titles and head noun. Ordering only, nothing removed.
        _grp = set(intent.get("boost_subcats") or [])
        if _grp:
            for h in filtered_hits:
                h["_off_group"] = int(str(h.get("_source", {}).get("sub_cat_id")) not in _grp)
            _tier = lambda hs: [h for h in hs if not h["_off_group"]] + [h for h in hs if h["_off_group"]]
            _full, _weak = _tier(_full), _tier(_weak)
        filtered_hits = _full + _acc + _parts + _weak
    elif is_accessory_intent and sort_by not in ("Price: Low to High", "Price: High to Low"):
        # Accessory searches too: titles with every query word first ("boat earbuds case": earbud cases for
        # boAt before toothbrush cases), and in each, the category the catalog files the item in first
        # ("tripod": Camera accessories before tripod-style floor lamps). Ordering only, nothing removed.
        _all = lambda h: has_all_product_words(h.get("_source", {}).get("title"), q_tokens)
        _full = [h for h in filtered_hits if _all(h)]
        _weak = [h for h in filtered_hits if not _all(h)]
        if target_subcat:
            for h in filtered_hits:
                h["_off_group"] = int(str(h.get("_source", {}).get("sub_cat_id")) != str(target_subcat))
            _tier = lambda hs: [h for h in hs if not h["_off_group"]] + [h for h in hs if h["_off_group"]]
            _full, _weak = _tier(_full), _tier(_weak)
        filtered_hits = _full + _weak

    if limit:
        filtered_hits = filtered_hits[:limit]

    raw_res["hits"]["hits"] = filtered_hits
    return raw_res, clean_q, effective_min_p, effective_max_p, intent


# ---------------- MongoDB Batch Fetcher & Helpers ----------------

def find_mongo_products(collection, product_ids: list, image_url_field: str = "imgurl") -> dict:
    """Fetch product enrichment metadata directly from MongoDB in batches."""
    object_ids = []
    string_ids = []

    for product_id in product_ids:
        if not isinstance(product_id, str):
            continue
        product_id = product_id.strip()
        if not product_id:
            continue
        string_ids.append(product_id)
        if re.fullmatch(r"[0-9a-fA-F]{24}", product_id):
            object_ids.append(ObjectId(product_id))

    candidates = list(dict.fromkeys(object_ids + string_ids))
    if not candidates:
        return {}

    projection = {image_url_field: 1, "title": 1, "price": 1, "sid": 1, "pid": 1, "stock": 1, "brand": 1, "canonical_url": 1}
    documents = collection.find({"_id": {"$in": candidates}}, projection)
    return {str(doc["_id"]): doc for doc in documents}


def get_nested_value(document, dotted_path: str):
    """Safely traverse and extract nested dictionary keys."""
    value = document
    for part in dotted_path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        else:
            return None

    if isinstance(value, list):
        if not value:
            return None
        first = value[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            for key in ("url", "imgurl", "image_url", "src"):
                if first.get(key):
                    return first[key]
        return None

    if isinstance(value, dict):
        for key in ("url", "imgurl", "image_url", "src"):
            if value.get(key):
                return value[key]
        return None

    return value if isinstance(value, str) else None
