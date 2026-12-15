import os
import http.client
http.client._MAXHEADERS = 1000

from dotenv import load_dotenv
from opensearchpy import OpenSearch

# An index name set in the shell wins over .env (e.g. to run a test API on another index).
_SHELL_INDEX = (os.environ.get("OPENSEARCH_INDEX") or "").strip()

# Load environment variables
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    load_dotenv(_env_path, override=True)
load_dotenv(override=True)

# OpenSearch Cluster Configuration
OPENSEARCH_URL = os.getenv("OPENSEARCH_URL", "").strip() or None
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "127.0.0.1").strip()
if OPENSEARCH_HOST.lower() == "localhost":
    OPENSEARCH_HOST = "127.0.0.1"
OPENSEARCH_PORT = int(str(os.getenv("OPENSEARCH_PORT", "9200")).strip())
OPENSEARCH_USER = os.getenv("OPENSEARCH_USER", "").strip() or None
OPENSEARCH_PASSWORD = os.getenv("OPENSEARCH_PASSWORD", "").strip() or None
OPENSEARCH_USE_SSL = os.getenv("OPENSEARCH_USE_SSL", "false").strip().lower() in ("true", "1", "yes")
OPENSEARCH_VERIFY_CERTS = os.getenv("OPENSEARCH_VERIFY_CERTS", "true").strip().lower() in ("true", "1", "yes")
OPENSEARCH_INDEX = _SHELL_INDEX or os.getenv("OPENSEARCH_INDEX", "products-v1").strip()
OPENSEARCH_POOL_MAXSIZE = max(1, int(os.getenv("OPENSEARCH_POOL_MAXSIZE", "20")))

# MongoDB Configuration
# Secret: set MONGO_URI in .env (never hard-code credentials here)
MONGO_URI = (os.getenv("MONGO_URI") or os.getenv("MONGODB_URI") or "").strip()
MONGO_DB = os.getenv("MONGO_DB", "fs_graph").strip()
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "price_graph").strip()
IMAGE_URL_FIELD = os.getenv("IMAGE_URL_FIELD", "imgurl").strip()

# Store Display Names for Target Supported Stores
STORE_DISPLAY_NAMES = {
    "1": "Flipkart",
    "2": "Amazon",
    "5": "JioMart",
    "6": "Tata CLiQ",
    "7": "Myntra",
    "9": "Ajio",
    "10": "Pepperfry",
    "13": "Croma",
    "14": "Reliance Digital",
    "15": "Meesho",
}

STORE_SLUGS = {
    "1": "flipkart",
    "2": "amazon",
    "5": "jiomart",
    "6": "tatacliq",
    "7": "myntra",
    "9": "ajio",
    "10": "pepperfry",
    "13": "croma",
    "14": "reliancedigital",
    "15": "meesho",
    1: "flipkart",
    2: "amazon",
    5: "jiomart",
    6: "tatacliq",
    7: "myntra",
    9: "ajio",
    10: "pepperfry",
    13: "croma",
    14: "reliancedigital",
    15: "meesho",
}

# The target list of active stores allowed in extraction & indexing
TARGET_STORE_IDS = [1, 2, 5, 6, 7, 9, 10, 13, 14, 15]

# Autocomplete Port defaults for legacy dashboard
AUTOCOMPLETE_PORT = 8008
AUTOCOMPLETE_ENDPOINT_URL = "http://127.0.0.1:8008/suggest"

# Production API Security & Authentication
# Comma-separated list of valid API keys for production clients
# Secret: set SEARCH_API_KEYS in .env (never hard-code keys here)
_raw_keys = os.getenv("SEARCH_API_KEYS") or os.getenv("SEARCH_API_KEY") or ""
API_KEYS = {k.strip() for k in _raw_keys.split(",") if k.strip()}
API_KEY_HEADER_NAME = "X-API-Key"
REQUIRE_API_KEY = os.getenv("REQUIRE_API_KEY", "false").strip().lower() in ("true", "1", "yes")


def get_mongo_client(timeout_ms: int = 5000):
    """Create and return a MongoDB client instance."""
    import pymongo
    if not MONGO_URI:
        raise RuntimeError("MONGO_URI is not set. Add it to search_api/.env (see .env.example).")
    return pymongo.MongoClient(MONGO_URI, serverSelectionTimeoutMS=timeout_ms)


def get_mongo_collection(timeout_ms: int = 5000):
    """Return the central MongoDB price_graph collection."""
    client = get_mongo_client(timeout_ms=timeout_ms)
    return client[MONGO_DB][MONGO_COLLECTION]



def get_opensearch_client(timeout: int = 10, max_retries: int = 2) -> OpenSearch:
    """
    Create and return an OpenSearch client instance using central configuration.
    Supports local instances and Cloud providers (AWS, Aiven, Bonsai).
    """
    client_kwargs = {
        "hosts": [OPENSEARCH_URL] if OPENSEARCH_URL else [{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
        "timeout": timeout,
        "max_retries": max_retries,
        "retry_on_timeout": True,
        "pool_maxsize": OPENSEARCH_POOL_MAXSIZE,
    }

    if OPENSEARCH_USER and OPENSEARCH_PASSWORD:
        client_kwargs["http_auth"] = (OPENSEARCH_USER, OPENSEARCH_PASSWORD)
        client_kwargs["use_ssl"] = True
        client_kwargs["verify_certs"] = OPENSEARCH_VERIFY_CERTS
    elif OPENSEARCH_USE_SSL:
        client_kwargs["use_ssl"] = True
        client_kwargs["verify_certs"] = OPENSEARCH_VERIFY_CERTS

    return OpenSearch(**client_kwargs)
