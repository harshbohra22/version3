import os
import json
from PIL import Image
import numpy as np

# Pipeline components
from yolo_detector import BroadPartDetector
import clip_embedder
import faiss_indexer
import database

class AutoPartsPipeline:
    def __init__(self):
        print("==========================================================")
        print("Initializing Auto Parts Detection & Identification Pipeline...")
        # 1. Initialize SQLite Database & ensure it is seeded
        database.initialize_database()
        
        # 2. Initialize Broad YOLO / Zero-Shot Detector
        self.detector = BroadPartDetector()
        
        # 3. Load/Verify CLIP Model
        clip_embedder.load_clip_model()
        
        # 4. Check if FAISS Index exists, if not build it
        if not os.path.exists(faiss_indexer.INDEX_PATH) or not os.path.exists(faiss_indexer.MAPPING_PATH):
            print("FAISS Index not detected. Building index from dataset...")
            success = faiss_indexer.build_index()
            if not success:
                print("Warning: FAISS indexing skipped. Make sure dataset directory contains visual reference images!")
        else:
            print("FAISS index loaded successfully.")
            
        print("Auto Parts Pipeline initialization complete.")
        print("==========================================================")

    def process_image(self, image_path, conf_threshold=0.25, top_k=3):
        """
        Executes the entire end-to-end parts catalog identification pipeline:
        Image -> YOLO Bounding Box -> Crop -> CLIP Vector -> FAISS Search -> SQL Metadata.
        
        Args:
            image_path (str): File system path to the input query image.
            conf_threshold (float): Bounding box detection confidence threshold.
            top_k (int): Number of database visual matches to return per detected part.
            
        Returns:
            dict: Structured prediction results containing details of detected parts and matched BOM.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Input image not found at: {image_path}")

        # Step 1: Detect bounding boxes broadly using YOLO (or Zero-Shot Contour fallback)
        print(f"\nStep 1: Running broad parts detection on: {os.path.basename(image_path)}")
        detections = self.detector.detect_parts(image_path, confidence_threshold=conf_threshold)
        print(f"Found {len(detections)} part candidates in image.")

        results = []
        
        # Step 2: Loop through each detected part box
        for i, det in enumerate(detections):
            box = det["box"]
            category = det["category"]
            det_conf = det["confidence"]
            crop_img = det["crop"]
            
            print(f"\nProcessing Part Detection [{i+1}] (Broad Category: '{category}', Box: {box}):")

            # Step 3: Extract CLIP features of the cropped part
            print("  Step 2: Generating CLIP visual feature vector...")
            try:
                crop_embedding = clip_embedder.get_image_embedding(crop_img)
            except Exception as e:
                print(f"  Error extracting CLIP embedding: {e}")
                continue

            # Step 4: Search vector database using FAISS
            print(f"  Step 3: Searching FAISS index for closest catalog matches (Top-{top_k})...")
            matches = faiss_indexer.search_similar_parts(crop_embedding, top_k=top_k)
            print(f"  Found {len(matches)} matching candidates in catalog database.")

            # Filter/Format matches to return rich metadata
            formatted_matches = []
            for match in matches:
                # Parse JSON fields from the database columns
                compatibility = []
                try:
                    compatibility = json.loads(match["compatibility"])
                except Exception:
                    compatibility = [match["compatibility"]]

                specifications = {}
                try:
                    specifications = json.loads(match["specifications"])
                except Exception:
                    specifications = {"specs": match["specifications"]}

                formatted_matches.append({
                    "part_id": match["id"],
                    "sku": match["sku"],
                    "name": match["name"],
                    "brand": match["brand"],
                    "oem_number": match["oem_number"],
                    "price": float(match["price"]),
                    "compatibility": compatibility,
                    "description": match["description"],
                    "stock": int(match["stock"]),
                    "specifications": specifications,
                    "confidence": float(match["confidence"]),
                    "l2_distance": float(match["l2_distance"]),
                    "ref_image": match["matched_ref_image"]
                })

            results.append({
                "detection_id": i + 1,
                "box": box,
                "broad_category": category,
                "detection_confidence": det_conf,
                "matches": formatted_matches
            })

        pipeline_response = {
            "query_image_path": os.path.abspath(image_path),
            "total_detections": len(results),
            "detections": results
        }
        
        return pipeline_response

if __name__ == "__main__":
    # Test stub
    print("Testing AutoPartsPipeline...")
    try:
        pipeline = AutoPartsPipeline()
        print("Pipeline class initialized.")
    except Exception as e:
        print(f"Failed to initialize Pipeline: {e}")
