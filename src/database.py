"""
src/database.py
Handles Zilliz/Milvus vector database connections, schema setup,
vector insertions, and similarity searching.
"""

from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema # type: ignore
from datetime import datetime
import time
import logging

# We import the clean variable names from config.py
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import MILVUS_URI, MILVUS_TOKEN, MILVUS_COLLECTION_NAME # type: ignore

logger = logging.getLogger(__name__)

# Global client - uses the variables imported from config
milvus_client = MilvusClient(uri=MILVUS_URI, token=MILVUS_TOKEN)

def setup_collection():
    """Checks, creates, indexes, and loads the biometric_voters collection."""
    try:
        if milvus_client.has_collection(MILVUS_COLLECTION_NAME):
            logger.info(f"[INFO] Dropping existing '{MILVUS_COLLECTION_NAME}' collection for a fresh presentation state...")
            milvus_client.drop_collection(MILVUS_COLLECTION_NAME)
            
        logger.info("[INFO] Creating fresh collection in Zilliz Cloud...")
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True, description="Auto PK"),
            FieldSchema(name="voter_name", dtype=DataType.VARCHAR, max_length=100, description="Full name"),
            FieldSchema(name="voter_aadhaar", dtype=DataType.VARCHAR, max_length=12, description="12-digit Aadhaar"),
            FieldSchema(name="has_voted", dtype=DataType.BOOL, description="Voted flag"),
            FieldSchema(name="registered_at", dtype=DataType.VARCHAR, max_length=30, description="ISO timestamp"),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=512, description="ArcFace 512-D embedding"),
        ]

        schema = CollectionSchema(
            fields=fields,
            description="Sentinel-Vote biometric voter records",
            enable_dynamic_field=False
        )

        milvus_client.create_collection(
            collection_name=MILVUS_COLLECTION_NAME,
            schema=schema
        )

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 64}
        )
        milvus_client.create_index(collection_name=MILVUS_COLLECTION_NAME, index_params=index_params)
        milvus_client.load_collection(MILVUS_COLLECTION_NAME)
        logger.info(f"[SUCCESS] Collection '{MILVUS_COLLECTION_NAME}' created successfully.")
            
    except Exception as e:
        logger.error(f"[ERROR] Failed to check, create, or load collection: {e}")

class HitProxy:
    """Proxy object to allow `.entity` attribute access on Milvus dictionary hits."""
    def __init__(self, hit_dict):
        self.distance = hit_dict.get("distance", 0.0)
        self.entity = hit_dict.get("entity", hit_dict)

def search_voter(embedding):
    """Search Zilliz for closest voter; returns hit object or None if no match found."""
    try:
        results = milvus_client.search(
            collection_name=MILVUS_COLLECTION_NAME,
            data=[embedding.tolist()],
            limit=1,
            output_fields=["voter_name", "voter_aadhaar", "has_voted"],
        )
        # Return nested list of HitProxies to match expected results[0][0].entity access
        if results and len(results) > 0 and len(results[0]) > 0:
            return [[HitProxy(results[0][0])]]
        return None
    except Exception as e:
        logger.error(f"Zilliz search error: {e}")
        return None

def record_new_voter(embedding, voter_full_name: str, voter_aadhaar: str) -> bool:
    """Insert a completely novel face into the DB to mark them as 'voted'."""
    try:
        milvus_client.insert(
            collection_name=MILVUS_COLLECTION_NAME,
            data=[{
                "voter_name":    voter_full_name,
                "voter_aadhaar": voter_aadhaar,
                "has_voted":     True,
                "registered_at": datetime.utcnow().isoformat(),
                "vector":        embedding.tolist()
            }],
        )
        return True
    except Exception as e:
        logger.error(f"Zilliz insert error: {e}")
        return False

def check_aadhaar_duplicate(voter_aadhaar: str):
    """Query Milvus to check if an Aadhaar number has already voted (with retry)."""
    for attempt in range(3):
        try:
            results = milvus_client.query(
                collection_name=MILVUS_COLLECTION_NAME,
                filter=f"voter_aadhaar == \"{voter_aadhaar}\"",
                output_fields=["voter_name", "voter_aadhaar"],
                limit=1
            )
            return results
        except Exception as e:
            logger.error(f"[ALERT] Query failed (attempt {attempt+1}/3): {e}")
            if attempt < 2:
                time.sleep(2)
    return []