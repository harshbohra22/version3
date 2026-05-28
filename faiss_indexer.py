import os
import json
import numpy as np
import faiss
import clip_embedder
import database

INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts_index.faiss")
MAPPING_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts_mapping.json")
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")

def build_index():
    """
    Scans the dataset directory, extracts CLIP embeddings for each image,
    builds a FAISS index, and saves it along with an ID-to-SKU mapping.
    """
    print("\n================== Building FAISS Vector Index ==================")
    if not os.path.exists(DATASET_DIR):
        print(f"Dataset directory not found: {DATASET_DIR}. Please run dataset_collector.py first!")
        return False

    # Retrieve catalog parts from database to verify existing parts
    parts_list = database.get_all_parts()
    sku_to_part = {p["sku"]: p for p in parts_list}

    embeddings = []
    mapping = []  # List of dicts matching FAISS vector indices to part metadata

    vector_count = 0
    # Walk through dataset folder
    for category in os.listdir(DATASET_DIR):
        category_path = os.path.join(DATASET_DIR, category)
        if not os.path.isdir(category_path):
            continue

        for filename in os.listdir(category_path):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            # File format is expected to be {SKU}_{index}.jpg (e.g., GSK-TY-11213_1.jpg)
            img_path = os.path.join(category_path, filename)
            
            # Extract SKU
            parts_of_name = filename.rsplit("_", 1)
            sku = parts_of_name[0]

            if sku not in sku_to_part:
                print(f"Warning: Image file {filename} refers to SKU '{sku}' which is not in the database catalog. Skipping.")
                continue

            part = sku_to_part[sku]

            print(f"Indexing [{vector_count}] - {sku} ({filename})...")
            try:
                # Generate CLIP embedding (512d)
                vector = clip_embedder.get_image_embedding(img_path)
                embeddings.append(vector)
                
                # Save metadata for this specific vector index
                mapping.append({
                    "faiss_id": vector_count,
                    "sku": sku,
                    "part_id": part["id"],
                    "name": part["name"],
                    "category": category,
                    "image_path": os.path.abspath(img_path),
                    "filename": filename
                })
                vector_count += 1
            except Exception as e:
                print(f"Error embedding {filename}: {e}")

    if not embeddings:
        print("No image embeddings were successfully generated. Index build aborted.")
        return False

    # Convert to float32 numpy array
    embeddings_np = np.vstack(embeddings).astype(np.float32)

    # Initialize standard FAISS index for L2 distance (512 dimensions)
    dimension = 512
    index = faiss.IndexFlatL2(dimension)
    
    # Add vectors to index
    index.add(embeddings_np)

    # Save index to disk
    faiss.write_index(index, INDEX_PATH)
    
    # Save mapping file to disk
    with open(MAPPING_PATH, "w") as f:
        json.dump(mapping, f, indent=4)

    print(f"FAISS Index successfully created at: {INDEX_PATH}")
    print(f"Mapping database saved at: {MAPPING_PATH}")
    print(f"Total visual vectors indexed: {index.ntotal}")
    return True

def search_similar_parts(query_embedding, top_k=3):
    """
    Searches the FAISS index for the closest visual matches to a query embedding.
    
    Args:
        query_embedding (np.ndarray): 512-dimensional normalized float32 vector.
        top_k (int): Number of nearest neighbors to retrieve.
        
    Returns:
        list of dict: List of matching part dictionary objects merged with confidence scores.
    """
    if not os.path.exists(INDEX_PATH) or not os.path.exists(MAPPING_PATH):
        print("FAISS index or mapping file does not exist. Attempting to build them...")
        success = build_index()
        if not success:
            return []

    # Load FAISS index and mappings
    index = faiss.read_index(INDEX_PATH)
    with open(MAPPING_PATH, "r") as f:
        mapping = json.load(f)

    # Reshape query embedding for FAISS query
    query_np = np.array([query_embedding]).astype(np.float32)
    
    # Search index
    # distances: L2 distances (lower is closer)
    # indices: vector IDs matching our mapping list
    distances, indices = index.search(query_np, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1 or idx >= len(mapping):
            continue

        meta = mapping[idx]
        part_details = database.get_part_by_id(meta["part_id"])
        
        if part_details:
            # Convert L2 distance to an approximate percentage confidence score
            # CLIP vectors are L2-normalized, so max distance is 2.0 (opposite direction)
            # Typically a close match is < 0.5. We convert L2 to similarity percentage:
            # Similarity = 1 - (distance / 2)
            similarity = float(1.0 - (dist / 2.0))
            confidence = max(0.0, min(1.0, similarity))

            match_info = dict(part_details)
            match_info["confidence"] = confidence
            match_info["l2_distance"] = float(dist)
            match_info["matched_ref_image"] = meta["image_path"]
            match_info["matched_ref_filename"] = meta["filename"]
            results.append(match_info)

    # Sort results by confidence descending
    results.sort(key=lambda x: x["confidence"], reverse=True)
    return results

if __name__ == "__main__":
    # Test index building if dataset exists
    if os.path.exists(DATASET_DIR):
        build_index()
    else:
        print("Dataset directory empty. Please run dataset_collector.py first.")
