import sys
import os
from src.database import MILVUS_COLLECTION_NAME, milvus_client, search_voter

def test_search():
    try:
        results = milvus_client.query(
            collection_name=MILVUS_COLLECTION_NAME,
            filter="id > 0",
            output_fields=["voter_name", "voter_aadhaar", "vector"],
            limit=2
        )
        print("Total Records:", len(results))
        for idx, res in enumerate(results):
            print(f"Record {idx}: Name: {res.get('voter_name')}, Aadhaar: {res.get('voter_aadhaar')}")
            
            # Let's search using the first vector to see the search hit format
            if idx == 0:
                vector = res['vector']
                
                # Using the search method directly
                search_res = milvus_client.search(
                    collection_name=MILVUS_COLLECTION_NAME,
                    data=[vector],
                    limit=2,
                    output_fields=["voter_name", "voter_aadhaar"]
                )
                print("\nRaw Search Results:", search_res)
                print("Search Result [0][0] type:", type(search_res[0][0]))
                
                # Test the current implementation
                hit = search_res[0][0]
                if isinstance(hit, dict):
                    entity = hit.get("entity", hit)
                    matched_name = entity.get("voter_name", "Unknown")
                    print(f"\nCurrent Logic Name: {matched_name}")
                    
                # The user's requested logic might look like:
                if hasattr(hit, 'entity'):
                    print(f"User Logic Name: {hit.entity.get('voter_name')}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_search()
