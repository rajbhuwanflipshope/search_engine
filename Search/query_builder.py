from nlp_utils import get_word_variants, apply_synonyms, COMPOUND_SPLITS
from config import TARGET_STORE_IDS
from taxonomy_learner import ACCESSORY_SUBCATS, subcat_ids_in_categories, subcat_ids_named

# Health/grocery subcategories, kept out of a search for electronic "tablet"
_MEDICINE_SUBCATS = sorted(set(subcat_ids_in_categories("health", "medicin", "pharma", "grocery"))
                           | set(subcat_ids_named("health", "medicin", "supplement", "vitamin", "ayurved")))

# ---------------------------------------------------------------------------
# Hard-exclude accessory suffix terms when query is a CORE PRODUCT search.
# These words in a title almost always mean it's a peripheral / accessory,
# NOT the main product — e.g. "Laptop Sleeve", "Dishwasher Cover", etc.
# Split into two tiers:
#   TIER1 → always exclude (pure accessory nouns with no ambiguity)
#   TIER2 → exclude only when the query token also appears (e.g. "laptop bag")
# ---------------------------------------------------------------------------
_ACCESSORY_HARD_EXCLUDE_TIER1 = [
    "sleeve", "sleve", "sleev",
    "cover", "covers", "typecover", "type cover", "bookcover", "book cover", "smart cover", "smart folio",
    "skin", "skins",
    "protector", "protectors", "screen guard", "screen protector",
    "tempered glass",
    "keyboard cover", "keyboard skin",
    "decal", "wrap", "sticker",
    "privacy screen",
]

_ACCESSORY_HARD_EXCLUDE_TIER2 = [
    # Bags / carrying
    "bag", "bags", "backpack", "backpacks", "pouch", "pouches",
    "carrying case", "carry case", "messenger bag", "tote",
    # Stands / mounts
    "stand", "stands", "holder", "holders", "mount", "mounts",
    "dock", "docking station", "cradle",
    # Cables / power
    "cable", "cables", "charger", "chargers", "adapter", "adapters",
    "power bank",
    # Cleaning
    "cleaning kit", "cleaner kit", "cleaning cloth", "dishcloth", "brush", "scrub", "scrubber",
    # Laptop / PC peripherals & cooling
    "cooling pad", "cooling", "lapdesk", "lap desk", "usb light", "table lamp", "lamp",
    "webcam", "keyboard", "mouse", "dongle", "riser", "kanken",
    "stylus", "pen", "pencil", "nib", "nibs", "folio", "otg",
    # Appliance spare parts / trays / lids / signs
    "tray", "trays", "turntable", "rack", "racks", "basket", "baskets",
    "lid", "lids", "gasket", "hose", "pipe", "filter", "filters",
    "sign", "signs", "magnet", "magnets", "bar", "wire", "mat",
]

# ---------------------------------------------------------------------------
# Synonym cross-boost map: when user searches term A, also boost results
# that contain term B so both expressions surface together.
# Key = canonical query token(s), Value = list of alternate phrases to boost.
# ---------------------------------------------------------------------------
_SYNONYM_CROSS_BOOST: dict[str, list[str]] = {
    "detergent powder":  ["washing powder", "laundry powder", "laundry detergent", "washing soap"],
    "washing powder":    ["detergent powder", "laundry powder", "washing soap"],
    "detergent":         ["washing powder", "detergent powder", "laundry detergent"],
    "dishwasher":        ["dish washing machine", "dish cleaner machine"],
    "refrigerator":      ["fridge"],
    "air conditioner":   ["ac", "split ac", "window ac", "inverter ac"],
    "smartphone":        ["mobile phone", "mobile"],
    "television":        ["smart tv", "led tv", "tv"],
    "washing machine":   ["front load washing machine", "top load washing machine"],
    "laptop":            ["notebook", "notebook computer"],
    "headphone":         ["headset", "over ear headphone", "on ear headphone"],
    "earphone":          ["earbud", "earbuds", "in ear earphone"],
    "earbuds":           ["tws", "truly wireless", "airdopes", "earphone"],
    "tws earphone":      ["truly wireless earphone", "wireless earbuds", "bluetooth earphone", "earbuds"],
    "smartwatch":        ["smart watch", "fitness watch"],
    "powerbank":         ["power bank"],
    "pendrive":          ["pen drive", "flash drive"],
    "water purifier":    ["ro water purifier", "water filter"],
    "sneakers":          ["casual shoes", "sports shoes", "running shoes"],
    "doodh":             ["toned milk", "full cream milk", "milk"],
}


def build_search_query_dsl(
    clean_q: str,
    q_tokens: list,
    core_query: str,
    target_subcat: str,
    detected_demo: str,
    is_accessory_intent: bool,
    accessory_subcats: list,
    core_device_subcats: list,
    effective_min_p: float,
    effective_max_p: float,
    unwanted_acc: list,
    is_core_hardware: bool = False,
    popular_brands: list = None,
    enforce_subcat_filter: bool = False,
    brand_query: str = None,
    learned_price_floor: float = None,
) -> dict:
    """
    Constructs the OpenSearch bool boosting query DSL for product search.
    Separates positive core matching clauses from relational accessory demotion clauses.
    """
    must_clauses = []
    filter_clauses = []
    should_clauses = []
    negative_clauses = []

    # Detect ampersand-joined brands like "h&m" / "h & m" before token splitting mangles them into ["h", "m"]
    import re as _re
    ampersand_brands = _re.findall(r'\b([a-z0-9]{1,3}\s*&\s*[a-z0-9]{1,3})\b', clean_q.lower())
    clean_amp_brands = [_re.sub(r'\s+', '', ab) for ab in ampersand_brands]

    # If a recognized brand token appears in a multi-word query (e.g. "noise earbuds", "msi laptop charger", "h&m jeans"),
    # require that brand token to match the 'brand' field so other brands don't hijack results.
    _MULTI_WORD_BRANDS = {
        "msi", "hp", "dell", "lenovo", "asus", "acer", "apple", "samsung", "microsoft",
        "oneplus", "xiaomi", "redmi", "realme", "vivo", "oppo", "motorola", "google",
        "nothing", "iqoo", "poco", "sony", "lg", "boat", "noise", "jbl", "bose",
        "sennheiser", "marshall", "skullcandy", "fire-boltt", "amazfit", "garmin",
        "canon", "nikon", "epson", "logitech", "sandisk", "philips", "bosch",
        "whirlpool", "prestige", "bajaj", "havells", "crompton", "usha", "voltas",
        "haier", "godrej", "panasonic", "daikin", "milton", "cello", "borosil",
        "nike", "adidas", "puma", "reebok", "skechers", "asics", "woodland", "bata",
        "crocs", "levis", "zara", "titan", "casio", "fastrack", "safari", "wildcraft",
        "dove", "nivea", "himalaya", "mamaearth", "loreal", "garnier", "lakme",
        "aashirvaad", "amul", "tata", "nestle", "britannia", "fortune", "maggi",
        "cadbury", "ariel", "tide", "dettol", "colgate", "sensodyne", "h&m", "hm",
    }
    if popular_brands:
        _MULTI_WORD_BRANDS = _MULTI_WORD_BRANDS.union({str(b).strip().lower() for b in popular_brands if b and len(str(b).strip()) >= 3})
    # Exclude generic English words that happen to be short/ambiguous unless matched as pure brand
    _MULTI_WORD_BRANDS -= {"one", "all", "star", "home", "best", "good", "life", "care", "gold", "pure", "fresh", "royal", "smart", "super", "power", "max", "pro", "air", "mini", "plus", "lite"}

    matched_brand_tokens = set()
    # Multi-word brand phrases (e.g. "fire boltt", "allen solly", "van heusen", "peter england")
    _MULTI_PHRASE_BRANDS = ("fire boltt", "allen solly", "van heusen", "peter england", "louis philippe", "tommy hilfiger", "american tourister", "surf excel", "mother dairy", "india gate")
    _cq_low_brand = clean_q.lower()
    if not brand_query:
        for mpb in _MULTI_PHRASE_BRANDS:
            if mpb in _cq_low_brand:
                mpb_parts = mpb.split()
                matched_brand_tokens.update(mpb_parts)
                must_clauses.append({
                    "match": {
                        "brand": {
                            "query": mpb,
                            "operator": "and",
                            "boost": 160.0,
                        }
                    }
                })
                break

    for ab in clean_amp_brands:
        parts = ab.split("&")
        if len(parts) == 2:
            matched_brand_tokens.update(parts)
            must_clauses.append({
                "bool": {
                    "should": [
                        {"term": {"brand.raw": {"value": ab.upper(), "boost": 200.0}}},
                        {"match_phrase": {"brand": {"query": ab, "slop": 0, "boost": 180.0}}},
                        {"span_near": {"clauses": [{"span_term": {"brand": parts[0]}}, {"span_term": {"brand": parts[1]}}], "slop": 0, "in_order": True, "boost": 180.0}},
                    ],
                    "minimum_should_match": 1
                }
            })

    if not brand_query and len(q_tokens) >= 2:
        for bt in q_tokens:
            if bt.lower() in _MULTI_WORD_BRANDS and bt.lower() not in matched_brand_tokens:
                matched_brand_tokens.add(bt.lower())
                must_clauses.append({
                    "match": {
                        "brand": {
                            "query": bt,
                            "boost": 150.0,
                        }
                    }
                })

    # Map iconic product-family nouns to their exclusive brand so "iphone 15 256gb" never returns "Redmi 15 256gb"
    _PRODUCT_FAMILY_BRAND = {
        "iphone": "apple", "iphones": "apple", "ipad": "apple", "ipads": "apple",
        "macbook": "apple", "airpods": "apple",
        "galaxy": "samsung", "bravia": "sony",
        "thinkpad": "lenovo", "ideapad": "lenovo",
        "vivobook": "asus", "zenbook": "asus",
        "pavilion": "hp", "victus": "hp", "inspiron": "dell",
    }
    if not brand_query:
        for pt_fam in q_tokens:
            fam_brand = _PRODUCT_FAMILY_BRAND.get(pt_fam.lower())
            if fam_brand and fam_brand not in matched_brand_tokens:
                matched_brand_tokens.add(fam_brand)
                must_clauses.append({
                    "match": {
                        "brand": {
                            "query": fam_brand,
                            "boost": 150.0,
                        }
                    }
                })
                break

    # For title/product matching, exclude already-enforced brand tokens (since brands like H&M, Zara, Puma
    # often store the brand ONLY in the 'brand' field and not in 'title', e.g. title="Straight Jeans", brand="H&M")
    # Also exclude demographic token from 'must' if target_subcat is already enforcing that demographic.
    product_tokens = [t for t in q_tokens if t.lower() not in matched_brand_tokens]
    if enforce_subcat_filter and target_subcat and detected_demo:
        demo_words = {"men", "man", "mens", "women", "woman", "womens", "ladies", "kids", "kid", "boy", "boys", "girl", "girls"}
        product_tokens = [t for t in product_tokens if t.lower() not in demo_words]
    if not product_tokens:
        product_tokens = list(q_tokens)

    # 1. Must Clause: query_string with synonym-expanded AND operator on product_tokens
    query_parts = []
    for t in product_tokens:
        variants = get_word_variants(t)
        expanded_variants = {v for v in variants if len(v) >= 2}
        if len(expanded_variants) > 1 and any(v != t for v in expanded_variants):
            var_terms = [f'"{v}"' if " " in v else v for v in sorted(expanded_variants, key=len)]
            query_parts.append(f"({' OR '.join(var_terms)})")
        else:
            query_parts.append(t)

    query_str_val = " AND ".join(query_parts) if query_parts else clean_q

    # 1. Matching Clauses: Strict match + Fuzzy Typo Fallback
    has_model_number = any(any(c.isdigit() for c in t) for t in product_tokens)

    # Strictly enforce alphanumeric/model/decimal tokens AND bidirectional number+unit forms
    # (e.g. "256gb" <-> "256 gb", "5kg" <-> "5 kg", "1.5 ton" <-> "1.5ton")
    _KNOWN_UNITS = {"gb", "tb", "mb", "kg", "g", "gm", "gms", "mg", "l", "ltr", "ml", "w", "watt", "watts", "ton", "tons", "inch", "inches", "cm", "mm", "mah", "hz", "v", "kw", "kva"}
    _unit_handled_indices = set()
    for idx_t, t in enumerate(product_tokens):
        if idx_t in _unit_handled_indices:
            continue
        t_low = t.lower()
        # Case A: spaced "<num> <unit>" (e.g. "5 kg", "256 gb", "1.5 ton")
        if _re.fullmatch(r'\d+(?:\.\d+)?', t_low) and idx_t + 1 < len(product_tokens) and product_tokens[idx_t + 1].lower() in _KNOWN_UNITS:
            u_low = product_tokens[idx_t + 1].lower()
            _unit_handled_indices.add(idx_t)
            _unit_handled_indices.add(idx_t + 1)
            must_clauses.append({
                "bool": {
                    "should": [
                        {"match": {"title": {"query": f"{t_low}{u_low}", "fuzziness": 0}}},
                        {"match_phrase": {"title": {"query": f"{t_low} {u_low}"}}},
                    ],
                    "minimum_should_match": 1,
                }
            })
            continue
        # Case B: joined "<num><unit>" (e.g. "5kg", "256gb", "1.5ton")
        m_num_unit = _re.fullmatch(r'(\d+(?:\.\d+)?)([a-z]+)', t_low)
        if m_num_unit and m_num_unit.group(2) in _KNOWN_UNITS:
            num_p, unit_p = m_num_unit.group(1), m_num_unit.group(2)
            _unit_handled_indices.add(idx_t)
            must_clauses.append({
                "bool": {
                    "should": [
                        {"match": {"title": {"query": t_low, "fuzziness": 0}}},
                        {"match_phrase": {"title": {"query": f"{num_p} {unit_p}"}}},
                    ],
                    "minimum_should_match": 1,
                }
            })
            continue
        # Case C: general model/alphanumeric token (e.g. "15", "s24", "flip5", "m3")
        # Match both joined ("flip5") and spaced ("flip 5") forms
        if any(c.isdigit() for c in t):
            m_alpha_num = _re.fullmatch(r'([a-z]+)(\d+(?:\.\d+)?)', t_low)
            if m_alpha_num:
                a_part, n_part = m_alpha_num.group(1), m_alpha_num.group(2)
                must_clauses.append({
                    "bool": {
                        "should": [
                            {"match": {"title": {"query": t, "fuzziness": 0}}},
                            {"match_phrase": {"title": {"query": f"{a_part} {n_part}"}}},
                        ],
                        "minimum_should_match": 1,
                    }
                })
            else:
                must_clauses.append({
                    "match": {
                        "title": {
                            "query": t,
                            "fuzziness": 0
                        }
                    }
                })

    # Rebuild query_tokens for query_string excluding spaced/joined unit tokens already handled by Case A/B
    _qs_tokens = [t for idx_t, t in enumerate(product_tokens) if idx_t not in _unit_handled_indices]
    if not _qs_tokens:
        _qs_tokens = list(product_tokens)
    query_parts = []
    # For long queries (>5 tokens), avoid (word OR words) expansion per token to stay well below Lucene's 1024 maxClauseCount
    _expand_variants = len(_qs_tokens) <= 5
    for t in _qs_tokens[:12]:
        if _expand_variants:
            variants = get_word_variants(t)
            expanded_variants = {v for v in variants if len(v) >= 2}
            if len(expanded_variants) > 1 and any(v != t for v in expanded_variants):
                var_terms = [f'"{v}"' if " " in v else v for v in sorted(expanded_variants, key=len)]
                query_parts.append(f"({' OR '.join(var_terms)})")
            else:
                query_parts.append(t)
        else:
            query_parts.append(t)
    query_str_val = " AND ".join(query_parts) if query_parts else clean_q

    if brand_query:
        # Pure Brand Intent: require the product's brand to match, preventing generic-word pollution
        # (e.g., "apple" -> Apple brand products, NOT "Apple Cider Vinegar" by American Garden)
        must_clauses.append({
            "match": {
                "brand": {
                    "query": brand_query,
                    "operator": "and",
                    "boost": 150.0,
                }
            }
        })
        should_clauses.append({"match": {"brand": {"query": brand_query, "boost": 150.0}}})

    _is_pure_phone_cat = (
        enforce_subcat_filter
        and str(target_subcat) == "1302"
        and len(product_tokens) == 1
        and product_tokens[0].lower() in ("phone", "phones", "smartphone", "smartphones", "mobile", "mobiles")
    )
    if _is_pure_phone_cat:
        # Category-level phone query: Samsung Galaxy, iPhone, OnePlus etc. don't always have "phone" in title;
        # sub_cat_id=1302 (Mobile phones) surfaces all phones across brands without price capping.
        pass
    elif len(product_tokens) <= 1:
        must_clauses.append({
            "query_string": {
                "query": query_str_val,
                "default_operator": "AND",
                "fields": ["title^8", "title.raw^15", "brand^5"]
            }
        })
    else:
        # Multi-term query: prodSearch-style composite matching across title + brand
        # Strongly prefer exact AND match; fuzzy fallback only for non-model words.
        # IMPORTANT: Never let 2-token queries degrade to matching only 1 token (e.g. "men" in "face cream for men").
        # Never let numeric/spec tokens (e.g. "15", "256gb") satisfy a query while dropping the core product name (e.g. "iphone")!
        # Disable fuzziness on long multi-word queries (>4 tokens) to prevent Lucene maxClauseCount (1024) overflow.
        _allow_fuzzy = (not has_model_number) and (len(product_tokens) <= 4)
        non_numeric_prod = [t for t in product_tokens if not any(c.isdigit() for c in t)]
        _must_toks = [non_numeric_prod[0], non_numeric_prod[-1]] if (len(non_numeric_prod) >= 6 and non_numeric_prod[-1] != non_numeric_prod[0]) else non_numeric_prod[:2]
        for nnt in _must_toks:
            if len(nnt) >= 3:
                word_clause = {
                    "multi_match": {
                        "query": nnt,
                        "fields": ["title^8", "brand^5"],
                        "fuzziness": "AUTO" if (_allow_fuzzy and len(nnt) >= 4) else 0,
                        "prefix_length": 2,
                    }
                }
                # "powerbank" must also match titles that say "Power Bank"
                phrases = sorted(v for v in get_word_variants(nnt) if " " in v and v.replace(" ", "") in COMPOUND_SPLITS)
                if phrases:
                    word_clause = {"bool": {"should": [word_clause] + [
                        {"match_phrase": {"title": {"query": p, "boost": 8.0}}} for p in phrases
                    ], "minimum_should_match": 1}}
                must_clauses.append(word_clause)

        msm_value = "100%" if len(product_tokens) <= 2 else ("3<45%" if len(product_tokens) >= 6 else "2<75%")
        must_clauses.append({
            "bool": {
                "should": [
                    {
                        "query_string": {
                            "query": query_str_val,
                            "default_operator": "AND",
                            "fields": ["title^10", "title.raw^20", "brand^5"],
                            "boost": 20.0
                        }
                    },
                    {
                        "multi_match": {
                            "query": " ".join(product_tokens[:12]),
                            "fields": ["title^5", "brand^8"],
                            "minimum_should_match": msm_value,
                            "fuzziness": "AUTO" if _allow_fuzzy else 0,
                            "prefix_length": 2,
                            "boost": 1.0
                        }
                    }
                ],
                "minimum_should_match": 1
            }
        })

    # 2. Filters (Price boundaries, Resolved Intent Category, & Target Stores)
    if effective_min_p is not None:
        filter_clauses.append({"range": {"price": {"gte": effective_min_p}}})
    if effective_max_p is not None:
        filter_clauses.append({"range": {"price": {"lte": effective_max_p}}})

    # Data-driven hardware price floor learned from OpenSearch subcategory price distribution
    q_tok_set_lower = {t.lower() for t in q_tokens}
    # With "under X", scale the floor down (at most 40% of X) instead of dropping it: keeps junk
    # (Rs 99 passes, toy phones, adaptors) out while still showing the cheap end of the range.
    if not is_accessory_intent and effective_min_p is None and learned_price_floor and learned_price_floor > 0:
        floor = learned_price_floor if effective_max_p is None else min(learned_price_floor, 0.4 * effective_max_p)
        filter_clauses.append({"range": {"price": {"gte": floor}}})

    # Exclude generic non-hardware noise (toys, cleaners, stickers, vibration pads) when searching core hardware/appliances
    if not is_accessory_intent and is_core_hardware:
        hw_noise = ("toy", "toys", "educational", "cleaner", "whitener", "cleaning", "service", "vibration", "knob", "knobs", "sticker", "stickers", "magnet", "magnets", "ball", "balls", "toothbrush")
        hw_must_not = [{"term": {"title": t}} for t in hw_noise if t not in q_tok_set_lower]
        if hw_must_not:
            filter_clauses.append({"bool": {"must_not": hw_must_not}})

    # Exclude medicine/pharma/consumables when user searches for electronic "tablet"
    if not is_accessory_intent and any(tok in ("tablet", "tablets") for tok in q_tok_set_lower):
        med_terms = {"medicine", "medicines", "capsule", "capsules", "vitamin", "vitamins", "ayurvedic", "herbal", "syrup", "supplement", "supplements", "chlorine", "camphor", "dishwasher", "mg", "mcg"}
        if not q_tok_set_lower.intersection(med_terms):
            med_must_not = [{"terms": {"sub_cat_id": _MEDICINE_SUBCATS}}]
            for mt in ("mg", "mcg", "ayurvedic", "herbal", "vitamin", "capsule", "capsules", "chlorine", "camphor", "dishwasher", "detergent"):
                med_must_not.append({"term": {"title": mt}})
            filter_clauses.append({"bool": {"must_not": med_must_not}})

    if target_subcat == "907" and q_tok_set_lower.intersection({"sex", "sexual", "adult", "intimate", "toy", "toys"}):
        should_clauses.append({"match": {"title": {"query": "massager vibrator wellness", "boost": 25.0}}})
        filter_clauses.append({"bool": {"must_not": [{"term": {"title": k}} for k in ("kids", "child", "children", "puzzle", "doll", "cocomelon", "train")]}})

    if target_subcat and enforce_subcat_filter and not is_accessory_intent:
        # Enforce high-confidence resolved subcategory as a filter when sorting by price or when core intent is clear
        filter_clauses.append({"term": {"sub_cat_id": str(target_subcat)}})

    # Intent-specific disambiguation for "inverter": user wants Power/Solar Inverter, NOT "Inverter Bulb" / "Inverter AC"
    if not is_accessory_intent and "inverter" in q_tok_set_lower:
        inv_other = {"bulb", "bulbs", "led", "lamp", "light", "ac", "split", "fridge", "refrigerator", "washing", "trolley", "fan"}
        if not q_tok_set_lower.intersection(inv_other):
            inv_must_not = [{"term": {"title": t}} for t in ("bulb", "bulbs", "led", "lamp", "b22", "e27", "ac", "refrigerator", "fridge", "washing", "trolley", "tubelight")]
            filter_clauses.append({"bool": {"must_not": inv_must_not}})

    # Intent-specific disambiguation for "water bottle": exclude water purifiers & dispensers
    if "bottle" in q_tok_set_lower or "bottles" in q_tok_set_lower:
        if not q_tok_set_lower.intersection({"purifier", "purifiers", "dispenser", "dispensers", "ro", "filter"}):
            wb_must_not = [{"term": {"title": t}} for t in ("purifier", "purifiers", "dispenser", "dispensers", "ro", "uv", "uf")]
            filter_clauses.append({"bool": {"must_not": wb_must_not}})

    # Intent-specific disambiguation for "charger": exclude standalone cables & car chargers unless asked
    if "charger" in q_tok_set_lower or "chargers" in q_tok_set_lower:
        chg_must_not = []
        if not q_tok_set_lower.intersection({"cable", "cables", "cord", "wire"}):
            chg_must_not.append({"term": {"title": "cable"}})
            chg_must_not.append({"term": {"title": "cables"}})
        if "car" not in q_tok_set_lower:
            chg_must_not.append({"match_phrase": {"title": "car charger"}})
        if chg_must_not:
            filter_clauses.append({"bool": {"must_not": chg_must_not}})

    # Intent-specific disambiguation for "pants"/"trousers": exclude kurta/dupatta/salwar ethnic sets unless asked
    if q_tok_set_lower.intersection({"pant", "pants", "trouser", "trousers"}):
        if not q_tok_set_lower.intersection({"kurta", "kurti", "dupatta", "salwar", "anarkali", "ethnic", "suit", "set"}):
            pant_must_not = [{"term": {"title": t}} for t in ("kurta", "kurti", "dupatta", "salwar", "anarkali")]
            filter_clauses.append({"bool": {"must_not": pant_must_not}})

    # Intent-specific disambiguation for "butter": user wants Dairy/Cooking Butter (Amul, Mother Dairy, Britannia),
    # NOT skincare/cosmetic items ("Vaseline Cocoa Butter", "Body Butter", "Lip Butter", "Shea Butter") unless requested.
    if "butter" in q_tok_set_lower:
        non_dairy_butter = {"cocoa", "coco", "shea", "body", "lip", "peanut", "almond", "cashew", "vaseline", "lotion", "cream", "jelly", "balm", "scrub", "soap"}
        if not q_tok_set_lower.intersection(non_dairy_butter):
            butter_must_not = [{"term": {"title": t}} for t in ("vaseline", "jelly", "conditioning", "lotion", "moisturizer", "moisturiser", "body", "lip", "shea", "cocoa", "coco", "balm", "scrub", "soap")]
            butter_must_not.append({"match": {"brand": "vaseline"}})
            filter_clauses.append({"bool": {"must_not": butter_must_not}})

    # Intent-specific disambiguation for "pencil"/"pencils": user wants Stationery Pencils,
    # NOT Apple/Tablet Stylus Pencils or Makeup (Lip/Eyebrow/Kajal) Pencils unless requested.
    if q_tok_set_lower.intersection({"pencil", "pencils"}):
        non_stationery_pencil = {"apple", "ipad", "tablet", "stylus", "usb", "magnetic", "lip", "eye", "eyebrow", "kajal", "eyeliner", "liner", "makeup", "cosmetic", "brow"}
        if not q_tok_set_lower.intersection(non_stationery_pencil):
            pencil_must_not = [{"term": {"title": t}} for t in ("apple", "ipad", "stylus", "lip", "eyebrow", "kajal", "eyeliner", "liner", "concealer", "makeup", "brow")]
            pencil_must_not.append({"match": {"brand": "apple"}})
            filter_clauses.append({"bool": {"must_not": pencil_must_not}})

    # Intent-specific disambiguation for "plate"/"plates": user wants Dinner/Serving Plates,
    # NOT appliances mentioning "(6 Plates)" or "with Ceramic Plates" (idli makers, cooktops, straighteners, etc.)
    if q_tok_set_lower.intersection({"plate", "plates"}):
        non_dinner_plate_terms = {"idli", "maker", "cooktop", "induction", "straightener", "sandwich", "waffle", "grill", "toaster", "number", "name", "weight", "dumbbell", "barbell", "switch", "socket", "faceplate"}
        if not q_tok_set_lower.intersection(non_dinner_plate_terms):
            plate_must_not = [{"term": {"title": t}} for t in ("idli", "cooktop", "induction", "straightener", "sandwich", "waffle", "grill", "toaster", "dumbbell", "barbell", "faceplate")]
            plate_must_not.append({"match_phrase": {"title": "with ceramic plates"}})
            plate_must_not.append({"match_phrase": {"title": "number plate"}})
            plate_must_not.append({"match_phrase": {"title": "name plate"}})
            filter_clauses.append({"bool": {"must_not": plate_must_not}})
            should_clauses.append({"match_phrase": {"title": {"query": "dinner plate", "boost": 25.0}}})
            should_clauses.append({"match_phrase": {"title": {"query": "dinner plates", "boost": 25.0}}})
            should_clauses.append({"match_phrase": {"title": {"query": "serving plate", "boost": 20.0}}})
    if not is_accessory_intent and "induction" in q_tok_set_lower:
        utensil_intent_words = {"cooker", "pressure", "tawa", "kadai", "kadhai", "pan", "frypan", "saucepan", "idli", "pot", "utensil", "utensils", "cookware", "base", "bottom", "kettle", "handi", "casserole"}
        if not q_tok_set_lower.intersection(utensil_intent_words):
            induction_utensil_must_not = [
                {"match_phrase": {"title": "induction base"}},
                {"match_phrase": {"title": "induction bottom"}},
                {"match_phrase": {"title": "induction friendly"}},
                {"match_phrase": {"title": "induction compatible"}},
                {"match_phrase": {"title": "pressure cooker"}},
            ]
            for ut_tok in ("tawa", "kadai", "kadhai", "frypan", "saucepan", "idli", "patila", "casserole", "handi", "appam", "dosa", "roti", "utensil", "cookware", "pan"):
                induction_utensil_must_not.append({"term": {"title": ut_tok}})
            filter_clauses.append({"bool": {"must_not": induction_utensil_must_not}})
            should_clauses.append({"match_phrase": {"title": {"query": "induction cooktop", "boost": 30.0}}})
            should_clauses.append({"match_phrase": {"title": {"query": "induction cook-top", "boost": 30.0}}})
            should_clauses.append({"match_phrase": {"title": {"query": "induction stove", "boost": 25.0}}})
            should_clauses.append({"match": {"title": {"query": "cooktop", "boost": 20.0}}})

    # Restrict to target stores whenever 'sid' is present in document
    target_store_terms = [{"term": {"sid": str(s)}} for s in TARGET_STORE_IDS] + [{"term": {"sid": int(s)}} for s in TARGET_STORE_IDS]
    filter_clauses.append({
        "bool": {
            "should": [
                {"bool": {"must_not": {"exists": {"field": "sid"}}}},
                *target_store_terms
            ],
            "minimum_should_match": 1
        }
    })

    # Hard-exclude accessory items at the filter level when user is searching for a CORE PRODUCT
    if not is_accessory_intent:
        q_tok_set = set(t.lower() for t in q_tokens)
        cq_low = clean_q.lower()
        hard_exclude_clauses = []

        if accessory_subcats:
            hard_exclude_clauses.append({"terms": {"sub_cat_id": accessory_subcats}})

        for acc_term in _ACCESSORY_HARD_EXCLUDE_TIER1 + _ACCESSORY_HARD_EXCLUDE_TIER2:
            acc_words = set(acc_term.split())
            # Never exclude if user explicitly asked for this accessory term (or its plural/singular)
            if acc_words.intersection(q_tok_set) or acc_term in cq_low:
                continue
            if any(w.rstrip("s") in {qt.rstrip("s") for qt in q_tok_set} for w in acc_words):
                continue
            # The query may hold the joined form: "powerbank" asks for "power bank" titles.
            if " " in acc_term and acc_term.replace(" ", "").rstrip("s") in {qt.rstrip("s") for qt in q_tok_set}:
                continue
            hard_exclude_clauses.append({"match_phrase": {"title": acc_term}})

        for prep in ("for", "compatible with", "suitable for", "designed for", "fit for", "fit with", "fits"):
            target_term = core_query or clean_q
            if target_term:
                hard_exclude_clauses.append({"match_phrase": {"title": f"{prep} {target_term}"}})
                singular_term = target_term.rstrip("s")
                if singular_term != target_term and len(singular_term) >= 3:
                    hard_exclude_clauses.append({"match_phrase": {"title": f"{prep} {singular_term}"}})

        # Exclude "safe" cookware/utensils when searching for appliances (e.g. "dishwasher" -> exclude "dishwasher safe" / "dishwasher & microwave safe")
        if "safe" not in q_tok_set:
            for appliance_tok in ("dishwasher", "microwave", "oven", "freezer"):
                if appliance_tok in cq_low:
                    hard_exclude_clauses.append({"term": {"title": "safe"}})
                    break

        # Exclude dishwasher consumables/detergents/organisers when user searches for the dishwasher appliance itself
        if "dishwasher" in cq_low:
            for dw_consumable in (
                "gel", "salt", "tablet", "tablets", "detergent", "powder", "liquid",
                "cleaner", "soap", "dispenser", "organiser", "organizer",
                "rinse", "freshener", "scrub", "pad"
            ):
                if dw_consumable not in q_tok_set:
                    hard_exclude_clauses.append({"term": {"title": dw_consumable}})

        if hard_exclude_clauses:
            filter_clauses.append({
                "bool": {
                    "must_not": hard_exclude_clauses
                }
            })

    # 3. Should Clauses (Relevance boosts)
    if not _is_pure_phone_cat:
        should_clauses.append({"match_phrase": {"title": {"query": clean_q, "boost": 20.0}}})
        should_clauses.append({"match_phrase_prefix": {"title": {"query": clean_q, "boost": 10.0}}})

        if q_tokens:
            should_clauses.append({
                "span_first": {
                    "match": {"span_term": {"title": q_tokens[0]}},
                    "end": 3,
                    "boost": 15.0
                }
            })
        if len(q_tokens) >= 2:
            should_clauses.append({
                "span_near": {
                    "clauses": [{"span_term": {"title": t}} for t in q_tokens[:3]],
                    "slop": 1,
                    "in_order": True,
                    "boost": 25.0
                }
            })

    if core_query and core_query != clean_q:
        should_clauses.append({"match_phrase": {"title": {"query": core_query, "boost": 8.0}}})

    if target_subcat:
        should_clauses.append({"term": {"sub_cat_id": {"value": target_subcat, "boost": 25.0}}})

    if detected_demo:
        should_clauses.append({"match": {"title": {"query": detected_demo, "boost": 3.0}}})

    # ---- Synonym cross-boost: surface products matching alternate phrases ----
    # e.g. user searched "washing powder" → also boost "detergent powder" titles
    _cq_lower = clean_q.lower()
    _cross_boosted = False
    for _canonical, _alternates in _SYNONYM_CROSS_BOOST.items():
        if _canonical in _cq_lower:
            for _alt in _alternates:
                should_clauses.append({"match_phrase": {"title": {"query": _alt, "boost": 12.0}}})
            _cross_boosted = True
            break
    if not _cross_boosted:
        # Also check if any alternate form maps back (e.g. user typed raw synonym)
        for _canonical, _alternates in _SYNONYM_CROSS_BOOST.items():
            for _alt in _alternates:
                if _alt in _cq_lower:
                    should_clauses.append({"match_phrase": {"title": {"query": _canonical, "boost": 12.0}}})
                    for _sibling in _alternates:
                        if _sibling != _alt:
                            should_clauses.append({"match": {"title": {"query": _sibling, "boost": 8.0}}})
                    break

    # Boost verified non-generic branded products over Generic / Unbranded spam
    should_clauses.append({
        "bool": {
            "must": [{"exists": {"field": "brand"}}],
            "must_not": [
                {"match": {"brand": "generic"}},
                {"match": {"brand": "unbranded"}},
                {"match": {"brand": "unknown"}},
            ],
            "boost": 8.0,
        }
    })

    # Boost dynamically mined top catalog brands across all categories
    if popular_brands:
        should_clauses.append({"terms": {"brand.raw": popular_brands, "boost": 22.0}})

    # Boost recognized flagship brands across all major e-commerce verticals
    TOP_BRANDS_QUERY = (
        "hp dell lenovo asus acer msi apple samsung microsoft oneplus xiaomi redmi realme vivo oppo motorola google nothing iqoo poco canon epson logitech sandisk wd seagate "
        "sony lg boat jbl bose sennheiser marshall skullcandy noise fire-boltt amazfit garmin titan casio fastrack nikon gopro "
        "bosch siemens ifb whirlpool faber voltas haier godrej panasonic daikin carrier hitachi philips prestige bajaj havells crompton usha orient kent aquaguard milton cello borosil pigeon butterfly sujata wonderchef "
        "surf excel ariel tide rin henko wheel ghadi sunlight vim dettol lizol harpic colgate pepsodent sensodyne dove nivea himalaya mamaearth loreal garnier lakme maybelline vaseline gillette pampers huggies tata amul nestle britannia fortune aashirvaad maggi cadbury "
        "mother dairy nandini gowardhan india gate daawat kohinoor saffola dhara sundrop patanjali dabur mdh everest catch haldiram parle sunfeast mtr nescafe bru taj mahal red label "
        "nike adidas puma reebok skechers asics woodland bata crocs levis allen solly van heusen peter england louis philippe tommy hilfiger zara h&m roadster hrx safari american tourister samsonite wildcraft skybags vip "
        "apsara nataraj doms camlin faber-castell staedtler pentel pilot classmate reynolds parker linc"
    )
    should_clauses.append({"match": {"brand": {"query": TOP_BRANDS_QUERY, "boost": 30.0}}})

    # Boost popular flagship product models / series (Amazon-style model popularity)
    POPULAR_MODELS_QUERY = (
        "iphone macbook airpods galaxy s23 s24 s25 nord pixel thinkpad ideapad inspiron pavilion victus vivobook zenbook surface "
        "rockerz airdopes quietcomfort wh-ch520 air max air force ultraboost bravia qled oled ecobubble truesteam serie"
    )
    should_clauses.append({"match": {"title": {"query": POPULAR_MODELS_QUERY, "boost": 14.0}}})
    should_clauses.append({"match_phrase": {"brand": {"query": "surf excel", "boost": 25.0}}})
    should_clauses.append({"match_phrase": {"brand": {"query": "ariel", "boost": 25.0}}})
    should_clauses.append({"match_phrase": {"brand": {"query": "tide", "boost": 25.0}}})

    # 4. Intent-Driven Negative Boosting
    if is_accessory_intent:
        if core_device_subcats:
            negative_clauses.append({"terms": {"sub_cat_id": core_device_subcats}})
    else:
        if accessory_subcats:
            negative_clauses.append({"terms": {"sub_cat_id": accessory_subcats}})

        target_term = core_query or clean_q
        for prep in ("for", "compatible with", "suitable for", "designed for", "fit for", "fit with", "fits"):
            negative_clauses.append({"match_phrase": {"title": f"{prep} {target_term}"}})

        for t in q_tokens[:3]:
            negative_clauses.append({"match_phrase": {"title": f"for {t}"}})
            negative_clauses.append({
                "span_near": {
                    "clauses": [
                        {"span_term": {"title": "for"}},
                        {"span_term": {"title": t}}
                    ],
                    "slop": 4,
                    "in_order": True
                }
            })

        if unwanted_acc:
            negative_clauses.append({
                "match": {
                    "title": {
                        "query": " ".join(unwanted_acc),
                        "boost": 5.0,
                    }
                }
            })

    search_query = {
        "boosting": {
            "positive": {
                "bool": {
                    "must": must_clauses,
                    "filter": filter_clauses,
                    "should": should_clauses,
                }
            },
            "negative": {
                "bool": {
                    "should": negative_clauses
                }
            },
            "negative_boost": 0.01,
        }
    }

    # Always boost by stored rating, rating_count, and price_graph data popularity (missing=0 is safe for unbackfilled docs)
    score_functions = [
        {
            "field_value_factor": {
                "field": "popularity",
                "factor": 80.0,
                "missing": 0.0,
            }
        },
        {
            "field_value_factor": {
                "field": "rating",
                "factor": 8.0,
                "missing": 0.0,
            }
        },
        {
            "field_value_factor": {
                "field": "rating_count",
                "factor": 12.0,
                "modifier": "log1p",
                "missing": 0.0,
            }
        },
    ]

    # Price Gaussian Decay for high-end core products
    if effective_max_p is not None and effective_max_p >= 2000 and is_core_hardware:
        score_functions.append({
            "gauss": {
                "price": {
                    "origin": effective_max_p * 0.85,
                    "scale": effective_max_p * 0.5,
                    "decay": 0.5,
                }
            },
            "weight": 15.0,
        })
    elif effective_min_p is None and effective_max_p is None and not brand_query:
        gauss_price_fn = {
            "gauss": {
                "price": {
                    "origin": 1000.0,
                    "scale": 3000.0,
                    "decay": 0.5,
                }
            },
            "weight": 28.0,
        }
        if not is_core_hardware:
            # Everyday-price sanity boost for apparel/fashion/general queries so ₹40,000+ luxury outliers
            # don't outrank mainstream ₹400–₹3,000 products when no price/luxury intent was requested.
            score_functions.append(gauss_price_fn)
        elif not enforce_subcat_filter and core_device_subcats:
            # Multi-subcategory queries (e.g. "v neck sweater") where effective_subcat is None:
            # apply everyday-price sanity boost to non-hardware documents only.
            score_functions.append({
                "filter": {"bool": {"must_not": [{"terms": {"sub_cat_id": core_device_subcats}}]}},
                **gauss_price_fn,
            })

    final_query = {
        "function_score": {
            "query": search_query,
            "functions": score_functions,
            "score_mode": "sum",
            "boost_mode": "sum",
        }
    }

    return final_query


def build_autocomplete_dsl(raw_q: str, tokens: list, user_wants_accessory: bool) -> dict:
    """Constructs the OpenSearch bool query DSL for live keystroke autocomplete."""
    if len(tokens) == 1:
        qs = f"{tokens[0]}*"
    else:
        qs = " ".join(tokens[:-1]) + f" {tokens[-1]}*"

    should_clauses = [
        {"span_first": {"match": {"span_term": {"title": tokens[0].lower()}}, "end": 3, "boost": 500.0}},
        {"match_phrase_prefix": {"title": {"query": raw_q, "boost": 200.0}}}
    ]

    bool_query = {
        "must": {
            "query_string": {
                "default_field": "title",
                "query": qs,
                "default_operator": "AND"
            }
        },
        "should": should_clauses
    }

    if not user_wants_accessory:
        bool_query["must_not"] = [{"terms": {"sub_cat_id": ACCESSORY_SUBCATS}}]
    else:
        bool_query["filter"] = [{"terms": {"sub_cat_id": ACCESSORY_SUBCATS}}]

    return {
        "size": 60,
        "_source": ["title", "sub_cat_id"],
        "query": {
            "bool": bool_query
        }
    }
