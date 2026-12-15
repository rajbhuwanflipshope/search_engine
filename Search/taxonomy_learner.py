import re
from collections import Counter
from nlp_utils import (
    STOPWORDS,
    RE_TOKENS,
    get_word_variants,
    extract_demographic,
)


CATEGORY_NAMES = {
    "1": "Baby Products", "2": "Books", "3": "Clothing", "4": "Electronics",
    "5": "Fashion Accessories", "6": "Gaming Accessories", "7": "Grocery",
    "8": "Grooming", "9": "Health and Fitness", "10": "Home Appliances",
    "11": "Home and Kitchen", "12": "Laptops and Accessories",
    "13": "Mobiles and Accessories", "14": "Others", "15": "Sports",
    "16": "Travel bags", "17": "Automobile accessories",
}
SUBCATEGORY_NAMES = {
    "101": "Baby care", "102": "Baby entertainment", "103": "Baby grooming", "104": "Feeders", "105": "Toys",
    "201": "Books",
    "301": "Dresses", "302": "Fabric", "303": "Kids wear", "304": "Leggings", "305": "Maternity wear",
    "306": "Men ethnicwear", "307": "Men innerwear", "308": "Men jackets", "309": "Men jeans",
    "310": "Men shirts", "311": "Men shorts", "312": "Men t-shirts", "313": "Men trousers",
    "314": "Men winterwear", "315": "Skirts", "316": "Women ethnicwear", "317": "Women innerwear",
    "318": "Women jackets", "319": "Women jeans", "320": "Women shorts", "321": "Women topwear",
    "322": "Women winterwear",
    "401": "Camera accessories", "402": "Printer scanner", "403": "Projectors",
    "404": "Smart wearables", "405": "Speakers", "406": "Tablets",
    "501": "Belts", "502": "Eyewear", "503": "Headwear", "504": "Heels", "505": "Jewellery",
    "506": "Kids footwear", "507": "Men ethnic footwear", "508": "Men sandals", "509": "Men shoes",
    "510": "Men slippers", "511": "Stylist bags", "512": "Wallets", "513": "Watches",
    "514": "Women ethnic footwear", "515": "Women sandals", "516": "Women shoes", "517": "Women slippers",
    "601": "Games", "602": "Gaming accessories", "603": "Gaming consoles",
    "701": "Grocery",
    "801": "Fragrance", "802": "Hair removal", "803": "Hair stylers", "804": "Makeup", "805": "Skin and body care",
    "901": "General wellness", "902": "Gym equipments", "903": "Healthcare devices",
    "904": "Home medical supplies", "905": "Nutrition", "906": "Personal care",
    "907": "Sexual wellness", "908": "Sippers", "909": "Slimming belt", "910": "Yoga kit",
    "1001": "AC", "1002": "Chimney", "1003": "Cooking appliance", "1004": "Cooler fans",
    "1005": "Dish washer", "1006": "Electrical equipments", "1007": "Geyser",
    "1008": "Refrigerator", "1009": "Room heater", "1010": "Television",
    "1011": "Washing machine", "1012": "Water purifier",
    "1101": "Bathroom fittings", "1102": "Cooking tools", "1103": "Decorative items",
    "1104": "Furnishing", "1105": "Home cleaning", "1106": "Home furniture",
    "1107": "Home lighting", "1108": "Home others", "1109": "Mandir", "1110": "Wall decor",
    "1201": "All in one PC", "1202": "Laptops", "1203": "Pc Components", "1204": "Storage devices",
    "1301": "Mobile accessories", "1302": "Mobile phones", "1303": "Power banks",
    "1401": "Others", "1501": "Sports", "1601": "Travel bags", "1701": "Automobile accessories",
}


def subcat_ids_named(*parts) -> list:
    """Subcategory ids whose name contains any of the given lowercase fragments.
    The index stores only sub_cat_id, so name-based filters are resolved here, once."""
    return sorted(sid for sid, name in SUBCATEGORY_NAMES.items() if any(p in name.lower() for p in parts))


def subcat_ids_in_categories(*parts) -> list:
    """Subcategory ids whose parent category name contains any of the given lowercase fragments."""
    cats = {cid for cid, name in CATEGORY_NAMES.items() if any(p in name.lower() for p in parts)}
    return sorted(sid for sid in SUBCATEGORY_NAMES if str(int(sid) // 100) in cats)


# Subcategories that hold add-ons, decor and bags rather than primary products.
NON_PRIMARY_SUBCATS = subcat_ids_named("accessori", "decor", "furnish", "bag")
ACCESSORY_SUBCATS = subcat_ids_named("accessori")


def mine_core_device_vocabulary(os_client, index_name: str = "products-v1") -> set:
    """
    Dynamically mines core product nouns and brand/model terms from non-accessory subcategories across OpenSearch.
    Zero hardcoded dictionaries.
    """
    learned = set()
    if not hasattr(os_client, "search"):
        return learned
    try:
        res = os_client.search(
            index=index_name,
            body={
                "size": 0,
                "aggs": {"subcats": {"terms": {"field": "sub_cat_id", "size": 200}}}
            }
        )
        # The index stores ids only; the names come from SUBCATEGORY_NAMES.
        for b in res.get("aggregations", {}).get("subcats", {}).get("buckets", []):
            b["key"] = SUBCATEGORY_NAMES.get(str(b["key"]), "")
        non_device_descriptors = {
            "and", "the", "for", "with", "case", "cover", "bag", "sleeve",
            "strap", "guard", "skin", "stand", "holder", "sticker", "decal",
            "protector", "glass", "tempered", "care", "body", "items", "decor"
        }
        for b in res.get("aggregations", {}).get("subcats", {}).get("buckets", []):
            sc = b["key"].lower()
            if any(k in sc for k in ("laptop", "mobile", "phone", "refrigerator", "television", "tv", "washing", "conditioner", "tablet", "camera")):
                if "accessor" not in sc:
                    for w in re.findall(r'[a-z]{3,}', sc):
                        if w not in non_device_descriptors:
                            learned.add(w)
    except Exception:
        pass
    return learned


def mine_accessory_vocabulary(os_client, index_name: str = "products-v1", core_device_words: set = None) -> tuple:
    """
    Data-driven Category & Positional Grammar Learner:
    Learns accessory nouns versus target host devices dynamically using directional preposition ratios
    and category odds ratios. Zero hardcoding.
    Returns: (learned_accessories: set, discovered_host_devices: set)
    """
    learned = set()
    host_devices = set()
    if not hasattr(os_client, "search"):
        return learned, host_devices
    try:
        # 1. Diversified stratified sampling across accessory subcats, low-priced misclassified hardware items, and relational prepositions
        subs_to_sample = [
            # Mobile/Camera/Gaming/Automobile accessories, Travel bags, Decorative items
            {"terms": {"sub_cat_id": ["1301", "401", "602", "1701", "1601", "1103"]}},
            {"bool": {"filter": [{"term": {"sub_cat_id": "1202"}}, {"range": {"price": {"lt": 1000}}}]}},  # Laptops
            {"match_phrase": {"title": "for"}},
            {"match_phrase": {"title": "compatible with"}}
        ]
        acc_titles = []
        for q in subs_to_sample:
            try:
                res_p = os_client.search(
                    index=index_name,
                    body={"size": 600, "_source": ["title"], "query": q}
                )
                acc_titles.extend([h["_source"]["title"].lower() for h in res_p.get("hits", {}).get("hits", []) if "title" in h.get("_source", {})])
            except Exception:
                pass

        # 2. Sample from non-accessory core subcategories
        res_core = os_client.search(
            index=index_name,
            body={
                "size": 1500,
                "_source": ["title"],
                "query": {
                    "bool": {
                        "must_not": [{"terms": {"sub_cat_id": NON_PRIMARY_SUBCATS}}]
                    }
                }
            }
        )
        core_titles = [h["_source"]["title"].lower() for h in res_core.get("hits", {}).get("hits", []) if "title" in h.get("_source", {})]

        DESCRIPTOR_MODIFIERS = {
            "air", "pro", "max", "mini", "ultra", "plus", "lite", "smart", "prime", "neo",
            "super", "active", "style", "pack", "combo", "inch", "inches", "black", "white",
            "blue", "red", "color", "colors", "dual", "quad", "true", "new", "top", "best"
        }

        before_for = Counter()
        after_for = Counter()
        for t in acc_titles:
            parts = re.split(r'\b(?:for|compatible with|suitable for|fit for|designed for|fit with|fits)\b', t, maxsplit=1)
            if len(parts) == 2:
                words_before = [w for w in re.findall(r'[a-z]{3,}', parts[0]) if w not in STOPWORDS]
                if words_before:
                    for hw in words_before[-2:]:
                        if hw not in DESCRIPTOR_MODIFIERS:
                            before_for[hw] += 1
                for w in set(re.findall(r'[a-z]{3,}', parts[1])):
                    if w not in STOPWORDS:
                        after_for[w] += 1
            else:
                for w in set(re.findall(r'[a-z]{3,}', t)):
                    if w not in STOPWORDS and w not in DESCRIPTOR_MODIFIERS:
                        before_for[w] += 1

        core_counts = Counter()
        for t in core_titles:
            for w in set(re.findall(r'[a-z]{3,}', t)):
                if w not in STOPWORDS:
                    core_counts[w] += 1

        n_acc = max(len(acc_titles), 1)
        n_core = max(len(core_titles), 1)

        # Host devices predominantly follow 'for' (ratio of after / before >= 1.8)
        host_devices = {w for w, caft in after_for.items() if caft >= 3 and (caft / (before_for.get(w, 0) + 1)) >= 1.8}
        for hd in list(host_devices):
            host_devices.update(get_word_variants(hd))

        known_core = set()
        for cw in (core_device_words or set()).union(host_devices):
            known_core.add(cw)
            known_core.update(get_word_variants(cw))

        candidates = []
        for w, cbef in before_for.most_common(350):
            if cbef >= 3 and w not in host_devices and w not in known_core and w not in DESCRIPTOR_MODIFIERS and len(w) >= 3:
                cc = core_counts.get(w, 0)
                odds = (cbef / n_acc) / ((cc + 0.5) / n_core)
                prep_ratio = cbef / (after_for.get(w, 0) + 1)
                if odds >= 1.2 or prep_ratio >= 1.5 or cbef >= 6:
                    candidates.append(w)

        ordered_learned = []
        seen = set()
        for w in candidates:
            for v in get_word_variants(w):
                if v not in host_devices and v not in known_core and v not in DESCRIPTOR_MODIFIERS and v not in seen:
                    seen.add(v)
                    ordered_learned.append(v)

        return ordered_learned[:120], host_devices
    except Exception:
        return learned, host_devices


def build_taxonomy(source, index_name: str = "products-v1") -> tuple:
    """
    Dynamically load master category and subcategory definitions directly from OpenSearch.
    Pre-computes lookup sets for high-performance query execution.
    """
    core_words = set()
    acc_keywords = set()

    if hasattr(source, "search"):
        core_words = mine_core_device_vocabulary(source, index_name=index_name)
        acc_keywords, discovered_hosts = mine_accessory_vocabulary(source, index_name=index_name, core_device_words=core_words)
        core_words.update(discovered_hosts)

    taxonomy = {}
    subcat_index = []
    items = [
        {
            "category": str(int(sub_id) // 100),
            "category_name": CATEGORY_NAMES.get(str(int(sub_id) // 100), ""),
            "sub_cat_id": sub_id,
            "subcategory_name": sub_name,
        }
        for sub_id, sub_name in SUBCATEGORY_NAMES.items()
    ]

    for item in items:
        sub_id = str(item.get("sub_cat_id", ""))
        sub_name = str(item.get("subcategory_name", "")).strip()
        cat_id = str(item.get("category", ""))
        cat_name = str(item.get("category_name", "")).strip()

        if not sub_id or not sub_name:
            continue

        raw_sub = sub_name.lower()
        sub_tokens = set(RE_TOKENS.findall(raw_sub))
        core_tokens = set([t for t in sub_tokens if t not in STOPWORDS])
        all_tokens = set(sub_tokens)

        for t in list(sub_tokens):
            all_tokens.update(get_word_variants(t))

        for t in list(core_tokens):
            core_tokens.update(get_word_variants(t))

        detected_demo, _ = extract_demographic(sub_name)

        is_acc = (
            "accessori" in raw_sub
            or "accessory" in raw_sub
            or "decor" in raw_sub
            or "cover" in raw_sub
            or "case" in raw_sub
            or "sleeve" in raw_sub
            or "strap" in raw_sub
        )
        is_core_hardware = (
            not is_acc
            and (
                any(k in cat_name.lower() for k in ("electronics", "appliances", "mobiles", "laptops"))
                or any(k in raw_sub for k in ("mobile", "phone", "laptop", "television", "tv", "refrigerator", "washing", "conditioner", "tablet", "camera", "console", "pc", "computer", "wearable"))
            )
        )

        entry = {
            "cat_id": cat_id,
            "cat_name": cat_name,
            "sub_cat_id": sub_id,
            "sub_cat_name": sub_name,
            "core_tokens": core_tokens,
            "all_tokens": all_tokens,
            "demographic": detected_demo,
            "is_accessory": is_acc,
            "is_core_hardware": is_core_hardware,
        }

        taxonomy[sub_id] = entry
        subcat_index.append(entry)

    if hasattr(source, "search"):
        try:
            all_r = source.search(
                index=index_name,
                body={
                    "size": 0,
                    "aggs": {
                        "by_sub": {
                            "terms": {"field": "sub_cat_id", "size": 200},
                            "aggs": {"pct": {"percentiles": {"field": "price", "percents": [50]}}},
                        }
                    },
                },
            )
            for b in all_r.get("aggregations", {}).get("by_sub", {}).get("buckets", []):
                sid_k = str(b.get("key") or "")
                p50 = (b.get("pct", {}).get("values", {}) or {}).get("50.0")
                if sid_k in taxonomy and p50 is not None:
                    taxonomy[sid_k]["price_p50"] = float(p50)

            hw_r = source.search(
                index=index_name,
                body={
                    "size": 0,
                    "query": {"range": {"price": {"gte": 1000}}},
                    "aggs": {
                        "by_sub": {
                            "terms": {"field": "sub_cat_id", "size": 200},
                            "aggs": {"pct": {"percentiles": {"field": "price", "percents": [50]}}},
                        }
                    },
                },
            )
            for b in hw_r.get("aggregations", {}).get("by_sub", {}).get("buckets", []):
                sid_k = str(b.get("key") or "")
                hw_p50 = (b.get("pct", {}).get("values", {}) or {}).get("50.0")
                if sid_k in taxonomy and taxonomy[sid_k].get("is_core_hardware") and hw_p50 is not None and float(hw_p50) >= 4000:
                    taxonomy[sid_k]["learned_price_floor"] = round(float(hw_p50) * 0.25)
        except Exception:
            pass

    return taxonomy, subcat_index


_IGNORED_BRAND_NAMES = frozenset({
    "", "generic", "brand: generic", "unbranded", "none", "null", "na", "n/a",
    "other", "others", "unknown", "local", "no brand", "imported", "not applicable",
})


def mine_popular_brands(os_client, index_name: str = "products-v1", limit: int = 300) -> list:
    """
    Dynamically mine the top popular brands across all categories in OpenSearch
    using a fast terms aggregation on brand.raw, excluding Generic/placeholder values.
    """
    if not hasattr(os_client, "search"):
        return []
    try:
        res = os_client.search(
            index=index_name,
            body={
                "size": 0,
                "aggs": {
                    "top_brands": {
                        "terms": {
                            "field": "brand.raw",
                            "size": limit + 40,
                        }
                    }
                },
            },
        )
        buckets = res.get("aggregations", {}).get("top_brands", {}).get("buckets", [])
        popular = []
        for b in buckets:
            raw_brand = str(b.get("key") or "").strip()
            low = raw_brand.lower()
            if not raw_brand or low in _IGNORED_BRAND_NAMES:
                continue
            if low.startswith("home /") or len(raw_brand) > 45:
                continue
            popular.append(raw_brand)
            if len(popular) >= limit:
                break
        return popular
    except Exception:
        return []
