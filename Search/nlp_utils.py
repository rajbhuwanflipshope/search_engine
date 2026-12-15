import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Standardized stop words (excluding brand and model terms)
BRAND_STOPWORD_EXCLUSIONS = frozenset({"nothing", "one", "off"})
STOPWORDS = frozenset(w for w in ENGLISH_STOP_WORDS if w not in BRAND_STOPWORD_EXCLUSIONS).union(
    {"under", "below", "above", "between", "from", "to", "and", "with"}
)

# Precompiled common structural regexes
RE_TOKENS = re.compile(r'[a-z0-9]+(?:\.[0-9]+)?', re.I)
RE_COMPATIBLE = re.compile(r'\b(?:for|compatible with|compatible for|compatible|compitable with|compitable|suitable for|suitable|fit for|fit with|fits|designed for)\b', re.I)
STORAGE_PATTERN = re.compile(r'\b(?:\d+\s*(?:gb|tb|mb)|\d{2,4}\s*gb)\b', re.I)

# Universal product derivative terms (parts, components, protection, peripherals, accessories)
UNIVERSAL_DERIVATIVE_TERMS = frozenset({
    # Power, charging & connectivity
    "battery", "batteries", "charger", "chargers", "adapter", "adapters", "cable", "cables",
    "cord", "cords", "wire", "wires", "connector", "connectors", "plug", "plugs", "jack", "jacks",
    # Protection, cases & skins
    "case", "cases", "cover", "covers", "skin", "skins", "guard", "guards", "glass", "glasses",
    "tempered", "protector", "protectors", "film", "films", "shield", "shields", "sleeve", "sleeves",
    "pouch", "pouches", "bag", "bags", "backpack", "backpacks", "sticker", "stickers", "decal", "decals", "wrap", "wraps",
    # Mounting, stands & holding
    "stand", "stands", "holder", "holders", "mount", "mounts", "bracket", "brackets", "tripod", "tripods",
    "dock", "docks", "cradle", "cradles", "strap", "straps", "band", "bands", "clip", "clips", "hook", "hooks",
    "trolley", "trolleys", "cart", "carts", "tray", "trays",
    # Peripherals, optics & solar
    "lens", "lenses", "panel", "panels", "mouse", "keyboard", "soundbar", "remote", "remotes", "controller", "controllers",
    # Replacement parts, spares & internal components
    "replacement", "replacements", "spare", "spares", "part", "parts", "fan", "fans", "hinge", "hinges",
    "keycap", "keycaps", "motherboard", "motherboards", "bezel", "bezels", "housing", "casing",
    "screw", "screws", "filter", "filters", "cartridge", "cartridges", "toner", "toners", "ink", "inks",
    "thermostat", "thermostats", "valve", "valves", "compressor", "compressors", "condenser", "condensers",
    "coil", "coils", "motor", "motors", "pcb", "pcbs", "gasket", "gaskets", "defrost", "relay", "relays",
    # Automotive / vehicle parts
    "headlight", "headlights", "horn", "horns", "lamp", "lamps", "bulb", "bulbs", "mirror", "mirrors",
    "bumper", "bumpers", "mudguard", "mudguards", "reflector", "reflectors",
    # Manuals / books / tutorials
    "manual", "manuals", "guide", "guides", "tutorial", "tutorials", "handbook", "handbooks", "book", "books",
    "teach", "training", "course", "courses"
})

# Universal sub-model variant / edition tokens (e.g. FE, Ultra, Pro, Max, Plus, Lite, Neo, etc.)
UNIVERSAL_SUBMODEL_MODIFIERS = frozenset({
    "fe", "ultra", "pro", "max", "plus", "lite", "neo", "mini", "se", "prime",
    "youth", "active", "zoom", "edge", "play", "power"
})

PRICE_PATTERNS = [
    re.compile(r'\b(?:between|from)\s+(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?k?)\s*(?:and|to|-)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?k?)\b', re.I),
    re.compile(r'\b(rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?k?)\s*(?:to|-)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?k?)\b', re.I),
    re.compile(r'\b(?:under|below|less\s+than|within|upto|up\s+to|<=?)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?k?)\b', re.I),
    re.compile(r'\b(?:above|over|more\s+than|greater\s+than|>=?)\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?k?)\b', re.I)
]

_NON_PRICE_RANGE_UNITS_RE = re.compile(
    r'^\s*(?:%|(?:percent|hour|hours|hr|hrs|h|min|mins|minute|minutes|sec|secs|km|kmph|mph|people|persons|person|times|x|year|years|yr|yrs|month|months|mo|day|days|week|weeks|inch|inches|in|cm|mm|m|ft|feet|kg|g|gm|gms|gram|grams|mg|ml|l|litre|litres|liter|liters|gb|tb|mb|hz|khz|mhz|ghz|watt|watts|w|v|volt|volts|amp|amps|mah|pcs|pc|pack|packs|piece|pieces|size|uk|us|eu|ton|tons|star|stars|gen|core|cores|seater|pin|pins|ply|tier|tiers|layer|layers|way|band|gauge)\b)',
    re.I,
)


# ---------------------------------------------------------------------------
# Synonym / Compound-word Map
#   Maps multi-word or variant phrases → canonical search term.
#   Ordering matters: longer/more-specific patterns first.
# ---------------------------------------------------------------------------
_SYNONYM_PATTERNS: list[tuple] = []

_RAW_SYNONYMS = [
    # --- compound word joins (space-split variants → single token) ---
    (r'\bdish\s+wash(?:er|ing)?\b',      'dishwasher'),
    (r'\bwash(?:ing)?\s+machine\b',       'washing machine'),
    (r'\bair\s+condition(?:er|ing)?\b',   'air conditioner'),
    (r'\bair\s+cool(?:er|ing)?\b',        'air cooler'),
    (r'\bwater\s+puri(?:fier|fy)?\b',     'water purifier'),
    (r'\bwater\s+heater\b',               'water heater'),
    (r'\bsmart\s+watch(?:es)?\b',         'smartwatch'),
    (r'\bpower\s+bank[s]?\b',             'powerbank'),
    (r'\bpen\s+drive[s]?\b',              'pendrive'),
    (r'\bhair\s+dry(?:er)?\b',            'hair dryer'),
    (r'\bmix(?:er|ie)\s+grinder\b',       'mixer grinder'),
    (r'\bmixie\b',                        'mixer grinder'),
    (r'\bt[\s-]+shirt[s]?\b',             't-shirt'),
    (r'\bgas\s+stove\b',                  'gas stove'),
    (r'\bchimney\s+hood\b',               'chimney'),
    (r'\bblue\s+tooth\b',                 'bluetooth'),
    (r'\bhand\s+blender\b',               'hand blender'),
    (r'\bread\s+me\b',                    'redmi'),
    (r'\bface\s*cream[s]?\b',             'face cream'),
    (r'\bface\s*wash(?:es)?\b',           'face wash'),
    (r'\bbody\s*wash(?:es)?\b',           'body wash'),
    (r'\bhand\s*wash(?:es)?\b',           'hand wash'),
    (r'\bhair\s*gel[s]?\b',               'hair gel'),
    (r'\bhair\s*oil[s]?\b',               'hair oil'),
    (r'\blip\s*balm[s]?\b',               'lip balm'),
    (r'\bsun\s*block\b',                  'sunscreen'),
    (r'\bmoisturiser[s]?\b',              'moisturizer'),
    (r'\bbatteries\b',                    'battery'),
    (r'\boff\s*duty\b',                   'off duty'),

    # --- spelling / voice-search fixes ---
    (r'\bwashing\s+power\b',              'washing powder'),
    (r'\bdeteg[re]+nt?\b',                'detergent'),
    (r'\bdeturgent\b',                    'detergent'),
    (r'\bdetergant\b',                    'detergent'),
    (r'\bwirelss\b',                      'wireless'),
    (r'\bbloototh\b',                     'bluetooth'),
    (r'\bsamsang\b',                      'samsung'),
    (r'\biphne\b',                        'iphone'),
    (r'\blaptopp\b',                      'laptop'),
    (r'\bnose\b(?=\s+(?:earbud|earbuds|bud|buds|tws|watch|smartwatch|neckband|headphone|speaker|air\s*buds))', 'noise'),
    (r'\bfire\s*-?\s*boltt?\b',          'fire boltt'),
    (r'\bone\s+plus\b',                   'oneplus'),
    (r'\bi\s+phone',                       'iphone'),
    (r'\ballen\s*solly\b',                'allen solly'),
    (r'\bvan\s*heusen\b',                 'van heusen'),
    (r'\bpeter\s*england\b',              'peter england'),
    (r'\bsalwar\s+suite[s]?\b',           'salwar suit'),
    (r'\bheadphon[e]?\b',                 'headphone'),
    (r'\bcharg[e]?r\b',                   'charger'),
    (r'\bphon[e]?\b(?!\s*case)',          'phone'),

    # --- Hinglish / phonetic spellings -> catalog words ---
    (r'\b(?:juta|joota|joote|jootey|jutey)\b', 'shoes'),
    (r'\b(?:ghadi|ghari|gadi\s+hath|ghadiyan)\b', 'watch'),
    (r'\b(?:mobail|mobaile|mobal)\b',     'mobile'),
    (r'\b(?:sutkes|sootcase|sutcase|sutkesh)\b', 'suitcase'),
    (r'\b(?:huddi|hudi|hoodi)\b',          'hoodie'),
    (r'\b(?:manja|manjha|manjaa)\b',       'kite thread'),
    (r'\b(?:bacch?on|bacch?e|bachcha|bachche)\b', 'kids'),
    (r'\b(?:aurat|mahila|mahilaon)\b',     'women'),
    (r'\b(?:aadmi|mard|purush)\b',         'men'),
    (r'\b(?:ladki|ladkiyon)\b',            'girls'),
    (r'\b(?:ladka|ladkon|ladke)\b',        'boys'),

    # --- product-name synonyms (variant → canonical) ---
    (r'\bwashing\s+powder\b',             'detergent powder'),  # expand to canonical
    (r'\blaundry\s+powder\b',             'detergent powder'),
    (r'\blaundry\s+detergent\b',          'detergent powder'),
    (r'\bcloth(?:es)?\s+wash(?:ing)?\b',  'detergent'),
    (r'\bfridge\b',                        'refrigerator'),
    (r'\bref(?:rigerator)?\b',             'refrigerator'),
    (r'\bac\b',                            'air conditioner'),
    (r'\bmobile\b',                        'smartphone'),
    (r'\bcell\s*phone\b',                  'smartphone'),
    (r'\blaptop\s+bag\b',                  'laptop sleeve bag'),
    # 'notebook' means a laptop only with computer context (hp notebook, notebook i5 8gb ram);
    # on its own ('notebook', 'note book', 'classmate notebook') it is a paper notebook.
    (r'\b((?:hp|dell|lenovo|asus|acer|msi|apple|macbook|thinkpad|ideapad|vivobook|zenbook|pavilion|inspiron|vostro|chromebook|i3|i5|i7|i9|ryzen|celeron|pentium|intel|amd|ram|ssd|hdd|gaming|windows|processor|gen|computer)\b.*?)\bnotebook\b',  r'\1laptop'),
    (r'\bnotebook\b(?=.*\b(?:hp|dell|lenovo|asus|acer|msi|apple|macbook|thinkpad|ideapad|vivobook|zenbook|pavilion|inspiron|vostro|chromebook|i3|i5|i7|i9|ryzen|celeron|pentium|intel|amd|ram|ssd|hdd|gaming|windows|processor|gen|computer)\b)',  'laptop'),
    (r'\bnotebook\b(?=\s*\d+\s*(?:gb|tb)\b)',  'laptop'),
    (r'\bearphone[s]?\b',                  'earphone'),
    (r'\bear\s*bud[s]?\b',                 'earbuds'),
    (r'\btrue\s*wireless\b',               'tws earphone'),
    (r'\btws\b',                           'tws earphone'),
    (r'\bspecs\b',                         'eyeglasses'),
    (r'\bchasma\b',                        'eyeglasses'),
]

_HINDI_WORDS = {
    "ड्रोन": "drone", "साइकिल": "cycle", "साईकिल": "cycle", "मोबाइल": "mobile", "मोबाईल": "mobile",
    "फोन": "phone", "फ़ोन": "phone", "घड़ी": "watch", "घडी": "watch", "घाडी़": "watch", "घाडी": "watch",
    "स्मार्ट": "smart", "वॉच": "watch", "वाच": "watch", "आरसी": "rc", "कार": "car", "स्पीकर": "speaker",
    "जूते": "shoes", "जूता": "shoes", "शूज": "shoes", "शूज़": "shoes", "रनिंग": "running",
    "स्पोर्ट्स": "sports", "नाईकी": "nike", "नाइकी": "nike", "सिम": "sim", "कार्ड": "card",
    "लैपटॉप": "laptop", "हेडफोन": "headphone", "ईयरबड्स": "earbuds", "साड़ी": "saree", "साडी": "saree",
    "कुर्ता": "kurta", "कुर्ती": "kurti", "बैग": "bag", "टीवी": "tv", "फ्रिज": "fridge", "जैकेट": "jacket",
    "शर्ट": "shirt", "टीशर्ट": "tshirt", "गिटार": "guitar", "बल्ला": "bat", "खिलौना": "toy",
    "खिलौने": "toys", "बच्चों": "kids", "बच्चे": "kids", "लड़कों": "boys", "लड़कियों": "girls",
    "पुरुष": "men", "महिला": "women", "चश्मा": "eyeglasses", "पतंग": "kite", "हेलीकॉप्टर": "helicopter",
    "वाली": "", "वाला": "", "वाले": "", "क्लिप": "clip", "हैंड": "hand", "जिओ": "jio", "जिओचा": "jio", "कैमरा": "camera", "चार्जर": "charger",
}
_HINDI_ORDER = sorted(_HINDI_WORDS, key=len, reverse=True)
_HAS_DEVANAGARI = re.compile(r'[\u0900-\u097F]')


def transliterate_hindi(text: str) -> str:
    if not _HAS_DEVANAGARI.search(text):
        return text
    for w in _HINDI_ORDER:
        if w in text:
            text = text.replace(w, f" {_HINDI_WORDS[w]} ")
    return text


# Pre-compile all synonym patterns once at import time
for _pat, _repl in _RAW_SYNONYMS:
    _SYNONYM_PATTERNS.append((re.compile(_pat, re.I), _repl))

# Conversational / shopping-intent fluff words that hurt strict AND matching
_SHOPPING_FLUFF_RE = re.compile(
    r'\b(?:best|top\s*rated|cheap|cheapest|affordable|budget|good|nice|quality|'
    r'original|genuine|branded|buy|online|india|latest|trending|popular|'
    r'recommended|show\s+me|find\s+me|i\s+want|looking\s+for|suggest|please|pls)\b',
    re.I
)


_HINGLISH_FILLER_RE = re.compile(
    r'\b(?:kitne|kitna|kitni|milegi|milega|milta|chahiye|dikhao|batao|wala|wali|wale|'
    r'ke\s+liye|ka\s+price|ki\s+price|ka\s+rate|kya|hai|hain|mein|aur|ka|ki|ke|kaa)\b',
    re.I,
)
_STORE_NAME_RE = re.compile(
    r'\b(?:on|from|in|at)?\s*(?:flipkart|amazon(?!\s+(?:echo|kindle|fire|alexa|basics|brand))|meesho|myntra|ajio|croma|jiomart|tata\s*cliq|reliance\s+digital)\b',
    re.I,
)


def strip_shopping_fluff(text: str) -> str:
    """Remove conversational / subjective shopping modifiers ('best', 'cheap', 'buy online') unless they leave the query empty."""
    cleaned = _SHOPPING_FLUFF_RE.sub(' ', text)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned if cleaned else text


_RE_PROMAX = re.compile(r'\bpromax\b', re.I)
_RE_MODEL_SUFFIX = re.compile(r'\b([a-z]*\d{1,3})(promax|pro|max|plus|ultra|mini|fe|lite|neo)\b', re.I)
_RE_FOLD_FLIP = re.compile(r'\b(z)?\s*(fold|flip)\s*(\d{1,2})\b', re.I)


def apply_synonyms(text: str) -> str:
    """Apply synonym map: compound-word join + variant → canonical normalisation."""
    for pattern, replacement in _SYNONYM_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def clean_and_normalize_text(text: str) -> str:
    """Normalize text to lowercase, strip shopping fluff, apply synonym expansion, correct high-frequency speech/spelling substitutions, and merge detached alphanumeric model tokens."""
    if not text:
        return ""
    t = transliterate_hindi(text.lower().strip())
    # Typing junk: "5+g" -> "5g", "128+gb" -> "128gb", "1000+0" -> "10000", "10k+" -> "10k", "100₹" -> "100"
    t = re.sub(r'(\d)\+0\b', r'\g<1>0', t)
    t = re.sub(r'(\d)\+(?=[a-z])', r'\1', t)
    t = re.sub(r'(\d)\+(?=\s|$)', r'\1', t)
    t = t.replace('₹', ' ')
    # Hinglish filler ("kitne ki milegi", "ke liye", "wala") and store names ("iphone 14 on flipkart")
    t = _HINGLISH_FILLER_RE.sub(' ', t)
    if len(t.split()) >= 2:
        t = _STORE_NAME_RE.sub(' ', t)
        # "iphone 14 price": a price question, not a product word (but keep "fisher price")
        if 'fisher' not in t:
            t = re.sub(r'\b(?:price|prices|rate|cost)\b', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    # Strip conversational shopping fluff ("best", "cheap", "buy online", etc.)
    t = strip_shopping_fluff(t)
    # Apply synonym / compound-word expansion
    t = apply_synonyms(t)
    # Split glued model names: "16pro" -> "16 pro", "s24fe" -> "s24 fe", "zfold7" -> "z fold 7"
    t = _RE_MODEL_SUFFIX.sub(r'\1 \2', t)
    t = _RE_PROMAX.sub('pro max', t)
    t = _RE_FOLD_FLIP.sub(lambda m: (m.group(1) + ' ' if m.group(1) else '') + m.group(2) + ' ' + m.group(3), t)
    # Merge split alphanumeric model tokens like "16 gb" → "16gb", "s 23" → "s23"
    t = re.sub(r'\b(\d+)\s+([a-z])\b', r'\1\2', t)
    t = re.sub(r'\b([a-z])\s+(\d+)\b', r'\1\2', t)
    # Split glued word+digit tokens like "gaming3" → "gaming 3", "iphone15" → "iphone 15"
    # while preserving short 1-4 letter model prefixes (e.g. "s23", "m4", "ps5", "rtx3050")
    t = re.sub(r'\b([a-z]{5,})(\d+)\b', r'\1 \2', t)
    return t


def clean_title(t: str) -> str:
    """
    Generalized title cleaning that preserves core brand/model phrases
    and eliminates bracketed specs, technical details, seller spam, and truncation markers.
    """
    if not t:
        return ""
    # 1. Strip non-ASCII emojis / unicode junk
    clean = re.sub(r'[^\x00-\x7F]+', ' ', t)
    # 2. Remove balanced parentheticals and brackets e.g. (12GB RAM, 256GB, Black) or [MAKSAFE]
    clean = re.sub(r'[\(\[\{].*?[\)\]\}]', '', clean)
    # 3. Remove unclosed trailing bracket or parenthesis
    clean = re.sub(r'[\(\[\{].*$', '', clean)
    # 4. Remove trailing ellipses or ...more
    clean = re.sub(r'\.{2,}.*$', '', clean)
    # 5. Cut off at natural delimiters (commas, pipes, colons, em-dashes, slashes)
    first_part = re.split(r'[,|:\-–/]', clean)[0].strip()
    # 6. Cut off seller marketing phrases
    first_part = re.split(r'\b(?:compatible with|designed for|with inside|pack of)\b', first_part, flags=re.I)[0].strip()
    # 7. Normalize whitespace
    first_part = re.sub(r'\s+', ' ', first_part).strip()
    # 8. Clean up trailing conjunctions or prepositions
    first_part = re.sub(r'\b(?:for|with|and|by|of|in|to)$', '', first_part, flags=re.I).strip()
    
    words = first_part.split()
    if len(words) > 8:
        first_part = " ".join(words[:7])
    return first_part


# Closed compounds that titles often write as two words ("Power Bank 20000mAh").
# The synonym map joins the user's words, so the two-word form must be accepted as a variant,
# or those titles cannot match at all. Only pairs where the split form is common in the catalog.
COMPOUND_SPLITS = {
    "powerbank": "power bank", "smartwatch": "smart watch", "pendrive": "pen drive",
    "keychain": "key chain", "facewash": "face wash", "hairdryer": "hair dryer",
    "earbud": "ear bud", "earbuds": "ear buds", "toothbrush": "tooth brush",
}


def get_word_variants(token: str) -> set:
    """Generate singular, plural, and common e-commerce acronym/synonym forms."""
    t = token.lower()
    variants = _base_word_variants(t)
    for v in list(variants):
        if v in COMPOUND_SPLITS:
            variants.add(COMPOUND_SPLITS[v])
    return variants


def _base_word_variants(t: str) -> set:
    variants = {t}
    if t in ("tv", "tvs", "television", "televisions"):
        variants.update({"tv", "tvs", "television", "televisions"})
    elif t in ("fridge", "fridges", "refrigerator", "refrigerators"):
        variants.update({"fridge", "fridges", "refrigerator", "refrigerators"})
    elif t in ("ac", "acs"):
        variants.update({"ac", "acs", "air conditioner", "air conditioners"})
    elif t in ("phone", "phones", "smartphone", "smartphones", "mobile", "mobiles"):
        variants.update({"phone", "phones", "smartphone", "smartphones", "mobile", "mobiles"})
    elif t in ("lube", "lubes", "lubricant", "lubricants"):
        variants.update({"lube", "lubes", "lubricant", "lubricants"})
    elif t.endswith("ies") and len(t) > 4:
        variants.add(t[:-3] + "y")
    elif t.endswith("es") and len(t) > 4 and (t[-3] in ("s", "x", "z") or t.endswith(("ches", "shes"))):
        variants.add(t[:-2])
    elif t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
        variants.add(t[:-1])
    else:
        if t.endswith("y") and len(t) > 2 and t[-2] not in "aeiou":
            variants.add(t[:-1] + "ies")
        elif t.endswith(("s", "x", "z", "ch", "sh")):
            variants.add(t + "es")
        else:
            variants.add(t + "s")
    return variants


def extract_demographic(text: str) -> tuple:
    """Dynamically determine demographic intent ('men', 'women', 'kids') from tokens."""
    tokens = set(RE_TOKENS.findall(text.lower()))
    for t in tokens:
        variants = get_word_variants(t)
        if any(v in ("men", "man", "male", "gents", "boy", "boys") for v in variants):
            return "men", t
        if any(v in ("women", "woman", "female", "ladies", "girl", "girls") for v in variants):
            return "women", t
        if any(v in ("kids", "kid", "children", "child", "baby", "toddler") for v in variants):
            return "kids", t
    return None, None


def _parse_price_num(val_str: str) -> float:
    s = val_str.strip().lower()
    if s.endswith("k"):
        return float(s[:-1]) * 1000.0
    return float(s)


def parse_price_intent(query_str: str) -> tuple:
    """Extract natural language price filters from search query (ignoring age/size/unit ranges like 4-5 years, 7-8 inch, 12-20cm)."""
    q = query_str
    min_price = None
    max_price = None

    # Between X and Y
    m = PRICE_PATTERNS[0].search(q)
    if m and not _NON_PRICE_RANGE_UNITS_RE.match(q[m.end():]):
        min_price = _parse_price_num(m.group(1))
        max_price = _parse_price_num(m.group(2))
        q = q[:m.start()] + " " + q[m.end():]
    else:
        # X to Y (require currency prefix OR max_price >= 50, and never followed by age/size/unit words)
        m = PRICE_PATTERNS[1].search(q)
        if m:
            has_curr = bool(m.group(1))
            p1 = _parse_price_num(m.group(2))
            p2 = _parse_price_num(m.group(3))
            if not _NON_PRICE_RANGE_UNITS_RE.match(q[m.end():]) and (has_curr or max(p1, p2) >= 50):
                min_price, max_price = p1, p2
                q = q[:m.start()] + " " + q[m.end():]
            else:
                m = None
        if not m:
            # Under X
            # ...unless a unit follows: "upto 60 hours", "upto 60% energy saving", "above 5 years"
            m = PRICE_PATTERNS[2].search(q)
            if m and _NON_PRICE_RANGE_UNITS_RE.match(q[m.end():]):
                m = None
            if m:
                max_price = _parse_price_num(m.group(1))
                q = q[:m.start()] + " " + q[m.end():]
            else:
                # Above X
                m = PRICE_PATTERNS[3].search(q)
                if m and _NON_PRICE_RANGE_UNITS_RE.match(q[m.end():]):
                    m = None
                if m:
                    min_price = _parse_price_num(m.group(1))
                    q = q[:m.start()] + " " + q[m.end():]

    if min_price is not None and max_price is not None and min_price > max_price:
        min_price, max_price = max_price, min_price

    if min_price is not None or max_price is not None:
        q = re.sub(r'(?:^|\s)(?:rupees?|rs\.?|inr|only|price|prices|priced|cost|range|budget|rate)(?=\s|$)|/-', ' ', q, flags=re.IGNORECASE)

    clean_q = re.sub(r'\s+', ' ', q).strip()
    return clean_q, min_price, max_price


def query_has_variant_or_color(query_str: str) -> bool:
    """Check if user query explicitly specifies a concrete storage or numerical variant."""
    return bool(STORAGE_PATTERN.search(query_str.lower()))


def is_compatibility_stuffed(title: str, query_tokens: list, derivative_words: set = None) -> bool:
    """
    Data-driven keyword stuffing and multi-model compatibility detector.
    If the user's queried product token repeats multiple times in the title:
    - Repeated 3+ times unconditionally (blatant SEO spam)
    - Repeated 2+ times with any derivative/accessory keyword, relational markers,
      or multi-model conjunction phrases (e.g. 'MacBook Pro & MacBook Air', 'iPhone 15 & iPhone 16')
    it is a third-party accessory, tutorial guide/book, or compatibility listing rather than the genuine product.
    """
    if not query_tokens or not title:
        return False
    t_lower = title.lower()
    derivs = set(derivative_words).union(UNIVERSAL_DERIVATIVE_TERMS) if derivative_words else set(UNIVERSAL_DERIVATIVE_TERMS)

    for tok in query_tokens:
        if len(tok) < 3:
            continue
        occurrences = len(re.findall(r'\b' + re.escape(tok) + r'\b', t_lower))
        if occurrences >= 2:
            # 1. Unconditional spam: repeated 3+ times
            if occurrences >= 3:
                return True
            # 2. Repeated 2 times AND contains any accessory/derivative word, relational marker, or multi-model joiner
            has_deriv = any(bool(re.search(r'\b' + re.escape(d) + r'\b', t_lower)) for d in derivs)
            has_relational = bool(re.search(r'\b(?:for|suitable for|compatible with|fit for)\b', t_lower))
            has_multi_model = bool(re.search(r'\b' + re.escape(tok) + r'\b.{0,40}?(?:\s[/&|+]\s|[,&+])\s*.{0,40}?\b' + re.escape(tok) + r'\b', t_lower))
            if has_deriv or has_relational or has_multi_model:
                return True

    if len(query_tokens) >= 2:
        q_phrase = " ".join(query_tokens)
        if len(re.findall(re.escape(q_phrase), t_lower)) >= 2:
            return True

    return False


RE_COMBO_WORDS = re.compile(r'\b(?:combo|bundle|pack\s+of\s+\d+|set\s+of\s+\d+)\b', re.I)
RE_CONJUNCTION = re.compile(r'\bwith\b|\s\+\s|(?:\s|^)&\s|\band\b', re.I)


def is_combo_listing(
    title: str,
    query_tokens: list = None,
    derivative_words: set = None,
    core_device_words: set = None
) -> bool:
    """
    Universally determine if a product title represents a bundled combo package containing
    a primary product along with secondary accessories or items across all categories.
    Zero hardcoded models, brands, or categories.
    """
    if not title:
        return False
    t_lower = title.lower()

    # 1. Explicit combo or bundle keyword across all product categories
    if RE_COMBO_WORDS.search(t_lower):
        return True

    # 2. Conjunction patterns joining multiple distinct products: "with ...", " + ...", " & ..."
    if re.search(r'\b(?:with|\+|&)\b', t_lower):
        parts = re.split(r'\bwith\b|\s\+\s|(?:\s|^)&\s', t_lower, maxsplit=1)
        prefix_tokens = set(RE_TOKENS.findall(parts[0]))
        suffix_tokens = set(RE_TOKENS.findall(parts[1])) if len(parts) > 1 else set()

        derivs = set(derivative_words) if derivative_words else set(UNIVERSAL_DERIVATIVE_TERMS)
        core_voc = set(core_device_words) if core_device_words else set()
        q_toks = set(query_tokens) if query_tokens else set()

        # If suffix contains any derivative / accessory / peripheral / bundle item
        if suffix_tokens.intersection(derivs):
            # And prefix has meaningful product or model tokens
            if len(prefix_tokens - STOPWORDS) >= 1:
                return True

        # If both sides contain distinct device, category, or query nouns (e.g. Inverter + Battery, Camera + Lens)
        if (prefix_tokens.intersection(q_toks) or prefix_tokens.intersection(core_voc)) and \
           (suffix_tokens.intersection(derivs) or suffix_tokens.intersection(core_voc)):
            return True

    return False



# Backward compatibility aliases
normalize_query = clean_and_normalize_text
