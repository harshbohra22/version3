import os
import json
import database
import dataset_collector
import faiss_indexer
from pipeline import AutoPartsPipeline

def run_verification_test():
    print("==================================================================")
    print("                MVP PIPELINE VERIFICATION TEST                    ")
    print("==================================================================")

    # 1. Step 1: Ensure SQLite Database is initialized and seeded
    print("\n--- [Step 1] Initializing SQLite database...")
    database.initialize_database()

    # 2. Step 2: Ensure visual dataset folders exist and bootstrap images
    print("\n--- [Step 2] Bootstrapping parts images catalog...")
    dataset_collector.collect_images_for_catalog()

    # 3. Step 3: Build/Rebuild FAISS Vector Index from the visual catalog
    print("\n--- [Step 3] Compiling FAISS vector index...")
    success = faiss_indexer.build_index()
    if not success:
        print("ERROR: Failed to build FAISS vector index. Aborting test.")
        return

    # 4. Step 4: Load Orchestrator Pipeline
    print("\n--- [Step 4] Instantiating End-to-End Parts Pipeline...")
    pipeline = AutoPartsPipeline()

    # 5. Step 5: Execute pipeline on a test image
    # We will pick one of the generated catalog images as a test query to verify matching correctness
    dataset_dir = dataset_collector.DATASET_DIR
    categories = ["gasket", "oil_filter", "brake_pad", "air_filter", "spark_plug"]
    
    test_image_path = None
    for cat in categories:
        cat_path = os.path.join(dataset_dir, cat)
        if os.path.exists(cat_path):
            files = [f for f in os.listdir(cat_path) if f.endswith(".jpg")]
            if files:
                # Select the first visual reference file as our test input
                test_image_path = os.path.join(cat_path, files[0])
                break

    if not test_image_path:
        print("ERROR: No test reference image could be found in the dataset folder. Aborting test.")
        return

    print(f"\n--- [Step 5] Running pipeline prediction query on: {test_image_path}...")
    try:
        response = pipeline.process_image(test_image_path, conf_threshold=0.25, top_k=2)
        
        # Verify and print results
        print("\n================== PIPELINE JSON RESPONSE ==================")
        print(json.dumps(response, indent=2))
        print("============================================================")
        
        # Assertion validations
        assert "total_detections" in response, "Response must include total detections count."
        assert response["total_detections"] > 0, "Pipeline should detect at least one candidate."
        
        first_det = response["detections"][0]
        assert "broad_category" in first_det, "Detection must include broad category label."
        assert "matches" in first_det, "Detection must include list of matches."
        assert len(first_det["matches"]) > 0, "Matched catalog results should be non-empty."
        
        best_match = first_det["matches"][0]
        print(f"\n[SUCCESS] PIPELINE VALIDATION PASSED SUCCESSFULLY!")
        print(f"   Broad Detection Category : '{first_det['broad_category']}' (conf: {first_det['detection_confidence']:.1%})")
        print(f"   Identified exact part    : {best_match['brand']} {best_match['name']} (SKU: {best_match['sku']}, OEM: {best_match['oem_number']})")
        print(f"   Visual Match Confidence  : {best_match['confidence']:.1%}")
        
    except Exception as e:
        print(f"\n[FAILURE] PIPELINE VALIDATION FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_verification_test()
