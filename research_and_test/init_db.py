from pymilvus import MilvusClient

# Your Zilliz Credentials
ENDPOINT = "https://in01-0ca5a70ec56ac65.gcp-us-west1.vectordb.zillizcloud.com:443"
TOKEN = "db_admin:Aq6.E,;onW}Pr>v}"

# Initialize the client
print("Connecting directly to Zilliz...")
client = MilvusClient(uri=ENDPOINT, token=TOKEN)

collection_name = "biometric_voters"

# Simple check to see if it exists
existing = client.list_collections()
if collection_name in existing:
    print(f"Collection '{collection_name}' exists. Dropping...")
    client.drop_collection(collection_name)

# Create the collection using simplified API (works with pymilvus 2.3.6+)
# No need to specify id_type - it will auto-default to int64
print(f"Creating collection '{collection_name}'...")
client.create_collection(
    collection_name=collection_name,
    dimension=512,
    auto_id=True,
    metric_type="L2"
)

print(f"SUCCESS: '{collection_name}' is now active on Zilliz!")