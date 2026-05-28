import streamlit as st
import os
import cv2
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import database
import faiss_indexer
from pipeline import AutoPartsPipeline
import dataset_collector

# Set page configuration with a premium dark-mode theme
st.set_page_config(
    page_title="Auto Parts AI MVP Pipeline",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Glassmorphic Dark-Mode CSS
CUSTOM_CSS = """
<style>
    /* Main body styling */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    .stApp {
        background-color: #0d0f14;
        font-family: 'Outfit', sans-serif;
        color: #e2e8f0;
    }
    
    /* Header Gradient styling */
    .main-title {
        background: linear-gradient(135deg, #3b82f6 0%, #10b981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
        letter-spacing: -0.05em;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }
    
    /* Glassmorphic card styling */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(59, 130, 246, 0.4);
    }
    
    /* Category Badges */
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    
    .badge-gasket { background-color: rgba(249, 115, 22, 0.15); color: #fb923c; border: 1px solid rgba(249, 115, 22, 0.3); }
    .badge-oil-filter { background-color: rgba(59, 130, 246, 0.15); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); }
    .badge-brake-pad { background-color: rgba(234, 179, 8, 0.15); color: #facc15; border: 1px solid rgba(234, 179, 8, 0.3); }
    .badge-air-filter { background-color: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
    .badge-spark-plug { background-color: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    
    /* Pricing Badge */
    .price-text {
        font-size: 1.6rem;
        font-weight: 700;
        color: #10b981;
    }
    
    /* SKU and OEM Labeling */
    .label-muted {
        color: #64748b;
        font-size: 0.85rem;
        font-weight: 500;
        text-transform: uppercase;
        margin-bottom: 2px;
    }
    
    .value-highlight {
        color: #f1f5f9;
        font-weight: 600;
        font-size: 1rem;
    }
    
    /* Confidence circular meter or pill */
    .confidence-pill {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.2) 0%, rgba(16, 185, 129, 0.2) 100%);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.4);
        padding: 4px 12px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.9rem;
    }

    /* Stock indicator status */
    .stock-in {
        color: #34d399;
        font-weight: 600;
    }
    .stock-low {
        color: #fb923c;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Helper function to generate clean overlay visualization
def draw_pipeline_overlay(image_path, detections):
    """Draws colored bounding boxes and text labels on the query image."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # Colors for each category
    colors = {
        "gasket": (249, 115, 22),       # Orange
        "oil_filter": (59, 130, 246),    # Blue
        "brake_pad": (234, 179, 8),      # Yellow
        "air_filter": (239, 68, 68),     # Red
        "spark_plug": (16, 185, 129)     # Green
    }
    
    # Try to load a clean font, or fall back to default
    try:
        # Simple font size scaling
        font = ImageFont.load_default()
    except IOError:
        font = None
        
    for det in detections:
        box = det["box"]
        category = det["broad_category"]
        conf = det["detection_confidence"]
        
        color = colors.get(category, (150, 150, 150))
        
        # Draw thick box outline
        for offset in range(3):
            draw.rectangle(
                [box[0] - offset, box[1] - offset, box[2] + offset, box[3] + offset],
                outline=color
            )
            
        # Draw label box
        label = f"{category.upper()} ({conf:.1%})"
        draw.rectangle([box[0], box[1] - 20, box[0] + 180, box[1]], fill=color)
        draw.text((box[0] + 5, box[1] - 17), label, fill=(255, 255, 255), font=font)
        
    return img

# Initialize BOM session state if it does not exist
if "bom_items" not in st.session_state:
    st.session_state["bom_items"] = []

# Initialize the pipeline object (cached)
@st.cache_resource
def get_pipeline():
    # Make sure database is seeded
    database.initialize_database()
    return AutoPartsPipeline()

pipeline = get_pipeline()

# Title and Header Panel
st.markdown('<div class="main-title">🤖 AUTO PARTS AI MVP PIPELINE</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Image → YOLO Broad Detect → Bounding Box Crop → CLIP Embedder → FAISS Semantic Similarity → SQL Bill of Materials (BOM)</div>', unsafe_allow_html=True)

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.markdown("### ⚙️ Pipeline Configurations")
conf_val = st.sidebar.slider("YOLO/Zero-Shot Detection Conf", 0.10, 0.90, 0.25, 0.05)
top_k_val = st.sidebar.slider("FAISS Retrieval Candidates (Top-K)", 1, 5, 3, 1)

st.sidebar.markdown("---")

# Quick Catalog Browser
st.sidebar.markdown("### 📦 Active Parts Catalog Database")
selected_cat = st.sidebar.selectbox("Category Filter", ["All", "Gasket", "Oil Filter", "Brake Pad", "Air Filter", "Spark Plug"])

# Retrieve from SQLite DB
if selected_cat == "All":
    parts_view = database.get_all_parts()
else:
    parts_view = database.get_parts_by_category(selected_cat.lower().replace(" ", "_"))

# Catalog add action directly from sidebar
st.sidebar.markdown("**Quick Add to BOM:**")
add_part_name = st.sidebar.selectbox("Select Part to Add", [f"{p['brand']} {p['name']} ({p['sku']})" for p in parts_view])
if st.sidebar.button("➕ Add Selected to BOM", use_container_width=True):
    selected_sku = add_part_name.split("(")[-1].replace(")", "")
    matching_part = database.get_part_by_sku(selected_sku)
    if matching_part:
        # Check if already in BOM
        exists = False
        for item in st.session_state["bom_items"]:
            if item["sku"] == matching_part["sku"]:
                item["quantity"] += 1
                exists = True
                break
        if not exists:
            st.session_state["bom_items"].append({
                "selected": True,
                "sku": matching_part["sku"],
                "oem_number": matching_part["oem_number"],
                "description": f"{matching_part['brand']} - {matching_part['name']}",
                "type": "S",
                "vendor": matching_part["brand"],
                "quantity": 1,
                "price": float(matching_part["price"])
            })
        st.toast(f"Added {matching_part['name']} to BOM!")

st.sidebar.markdown("---")

# Admin Tools
st.sidebar.markdown("### 🛠️ MVP Index & Dataset Tools")
if st.sidebar.button("Re-run Image Scraper & Generator"):
    with st.spinner("Executing dataset bootstrapping collector..."):
        dataset_collector.collect_images_for_catalog()
    st.sidebar.success("Successfully gathered 125 reference images!")

if st.sidebar.button("Rebuild FAISS Vector Index"):
    with st.spinner("Extracting CLIP features and compiling FAISS index..."):
        success = faiss_indexer.build_index()
        if success:
            st.sidebar.success("FAISS index built successfully!")
        else:
            st.sidebar.error("Failed to build FAISS index. Run the Image Scraper first!")

# ----------------- MAIN LAYOUT -----------------
tab1, tab2 = st.tabs(["🚀 Real-Time Detection Arena", "📋 Interactive BOM & Specifications"])

# Define demo image directories
DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_queries")
os.makedirs(DEMO_DIR, exist_ok=True)

# Generate basic demo query images if they do not exist
def create_demo_query_images():
    # If empty, copy a few synthetic images from dataset
    dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    if os.path.exists(dataset_dir):
        categories = ["gasket", "oil_filter", "brake_pad", "spark_plug"]
        for cat in categories:
            cat_path = os.path.join(dataset_dir, cat)
            if os.path.exists(cat_path):
                files = [f for f in os.listdir(cat_path) if f.endswith(".jpg")]
                if files:
                    src = os.path.join(cat_path, files[0])
                    dest = os.path.join(DEMO_DIR, f"demo_{cat}.jpg")
                    if not os.path.exists(dest):
                        img = Image.open(src)
                        img.save(dest)

create_demo_query_images()

query_image_path = None

with tab1:
    st.markdown("### Upload an Image or Select a Standard Query Demo:")
    
    # Showcase standard demo buttons
    demo_cols = st.columns(4)
    demo_files = {
        "Valve Cover Gasket Demo": "demo_gasket.jpg",
        "Oil Filter Canister Demo": "demo_oil_filter.jpg",
        "Brake Pad Caliper Demo": "demo_brake_pad.jpg",
        "Spark Plug Terminal Demo": "demo_spark_plug.jpg"
    }
    
    selected_demo = None
    for idx, (label, fname) in enumerate(demo_files.items()):
        path = os.path.join(DEMO_DIR, fname)
        if os.path.exists(path):
            if demo_cols[idx].button(label, use_container_width=True):
                selected_demo = path
                
    st.markdown("##### OR Upload custom parts photo:")
    uploaded_file = st.file_uploader("Drag and drop photo here...", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        # Save uploaded image to query location
        temp_query_path = os.path.join(DEMO_DIR, "temp_uploaded_query.jpg")
        image = Image.open(uploaded_file).convert("RGB")
        image.save(temp_query_path)
        query_image_path = temp_query_path
    elif selected_demo is not None:
        query_image_path = selected_demo

    if query_image_path:
        with st.spinner("Processing image through complete AI Detection Pipeline (YOLO ➔ CLIP ➔ FAISS ➔ SQL)..."):
            try:
                # Execute full pipeline!
                response = pipeline.process_image(query_image_path, conf_threshold=conf_val, top_k=top_k_val)
                
                st.success(f"Processing Complete! Identified {response['total_detections']} visual parts.")
                
                # Auto-add identified parts to BOM
                added_count = 0
                for det in response["detections"]:
                    if det["matches"]:
                        best = det["matches"][0]
                        # Check if already in BOM
                        exists = False
                        for item in st.session_state["bom_items"]:
                            if item["sku"] == best["sku"]:
                                item["quantity"] += 1
                                exists = True
                                break
                        if not exists:
                            st.session_state["bom_items"].append({
                                "selected": True,
                                "sku": best["sku"],
                                "oem_number": best["oem_number"],
                                "description": f"{best['brand']} - {best['name']}",
                                "type": "S",
                                "vendor": best["brand"],
                                "quantity": 1,
                                "price": float(best["price"])
                            })
                            added_count += 1
                
                if added_count > 0:
                    st.toast(f"Automatically added {added_count} newly detected parts to your Bill of Materials (BOM)!")
                
                # ----------------- COLUMN LAYOUT -----------------
                col_left, col_right = st.columns([1.1, 1.0])
                
                with col_left:
                    st.markdown("### 🖥️ Pipeline Highlights Visualization")
                    # Draw labeled boxes on image
                    highlighted_img = draw_pipeline_overlay(query_image_path, response["detections"])
                    st.image(highlighted_img, caption="Query image with identified parts bounding boxes", use_container_width=True)
                    
                with col_right:
                    st.markdown("### 🔬 Visual Cropping & Matches")
                    
                    if not response["detections"]:
                        st.info("No parts identified above the confidence threshold. Adjust configurations in the sidebar!")
                    
                    for det in response["detections"]:
                        det_id = det["detection_id"]
                        cat = det["broad_category"]
                        box = det["box"]
                        conf = det["detection_confidence"]
                        matches = det["matches"]
                        
                        # Generate the crop dynamically from image
                        full_img = Image.open(query_image_path)
                        crop_img = full_img.crop((box[0], box[1], box[2], box[3]))
                        
                        # Display inside glass-card
                        with st.container():
                            st.markdown(f"""
                            <div class="glass-card">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                                    <span class="badge badge-{cat.replace('_', '-')}">{cat.replace('_', ' ')}</span>
                                    <span class="confidence-pill">YOLO: {conf:.1%}</span>
                                </div>
                            """, unsafe_allow_html=True)
                            
                            c_crop, c_match = st.columns(2)
                            
                            with c_crop:
                                st.markdown("**Crop Frame:**")
                                st.image(crop_img, use_container_width=True)
                                
                            with c_match:
                                if matches:
                                    best_match = matches[0]
                                    st.markdown(f"**FAISS Best Match ({best_match['confidence']:.1%}):**")
                                    # Show the reference catalog image
                                    if os.path.exists(best_match["ref_image"]):
                                        st.image(Image.open(best_match["ref_image"]), use_container_width=True)
                                    else:
                                        st.caption("Reference image placeholder")
                                else:
                                    st.caption("No matching catalog part.")
                                    
                            if matches:
                                best = matches[0]
                                stock_html = f'<span class="stock-in">IN STOCK ({best["stock"]})</span>' if best["stock"] > 10 else f'<span class="stock-low">LOW STOCK ({best["stock"]})</span>'
                                st.markdown(f"""
                                    <div style="margin-top: 12px;">
                                        <div class="label-muted">Identified OEM Part</div>
                                        <div class="value-highlight">{best['brand']} {best['name']}</div>
                                        <div style="display: flex; justify-content: space-between; margin-top: 8px;">
                                            <div>
                                                <span class="label-muted">SKU:</span> <code style="color: #60a5fa;">{best['sku']}</code>
                                            </div>
                                            <div>
                                                <span class="label-muted">OEM:</span> <code style="color: #34d399;">{best['oem_number']}</code>
                                            </div>
                                        </div>
                                        <div style="display: flex; justify-content: space-between; margin-top: 8px; align-items: center;">
                                            <span class="price-text">${best['price']:.2f}</span>
                                            <div>{stock_html}</div>
                                        </div>
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown("</div>", unsafe_allow_html=True)
                                
                # Save the last response to session state for Tab 2
                st.session_state["last_response"] = response
                
            except Exception as e:
                st.error(f"Pipeline Execution Failed: {e}")
                st.info("Ensure all requirements are completely installed via 'pip install -r requirements.txt'")
    else:
        # Initial empty state
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px; border: 2px dashed rgba(255,255,255,0.08); border-radius: 16px;">
            <h2 style="color: #94a3b8; font-weight: 300;">Choose an image to activate the pipeline</h2>
            <p style="color: #64748b; font-size: 0.95rem;">Select one of our four standard catalog demo queries above, or upload a custom image</p>
        </div>
        """, unsafe_allow_html=True)

with tab2:
    st.markdown("### 📋 Interactive Bill of Materials (BOM) & Specifications")
    
    if st.session_state["bom_items"]:
        # Control Actions for BOM
        col_actions_1, col_actions_2, col_actions_3 = st.columns([1, 1, 3])
        if col_actions_1.button("🗑️ Clear BOM List", use_container_width=True):
            st.session_state["bom_items"] = []
            st.rerun()
            
        import pandas as pd
        
        # Convert items to Dataframe for display & editing
        df_items = pd.DataFrame(st.session_state["bom_items"])
        
        # Assign line index (1, 2, 3...)
        df_items.insert(1, "Index", range(1, len(df_items) + 1))
        
        # Display editable grid matching the user's screenshot layout
        st.markdown("##### 📝 Active BOM Builder Sheet (Editable Grid)")
        
        edited_df = st.data_editor(
            df_items,
            column_config={
                "selected": st.column_config.CheckboxColumn(
                    "Select",
                    help="Include in BOM Totals",
                    default=True,
                    width="small"
                ),
                "Index": st.column_config.NumberColumn(
                    "Index",
                    disabled=True,
                    width="small"
                ),
                "sku": st.column_config.TextColumn(
                    "Part Number / SKU",
                    disabled=True,
                    width="medium"
                ),
                "oem_number": st.column_config.TextColumn(
                    "OEM Number",
                    disabled=True,
                    width="medium"
                ),
                "description": st.column_config.TextColumn(
                    "Part Name / Description",
                    disabled=True,
                    width="large"
                ),
                "type": st.column_config.SelectboxColumn(
                    "Type",
                    options=["S", "A", "N"],
                    default="S",
                    width="small"
                ),
                "vendor": st.column_config.TextColumn(
                    "Vendor / Supplier",
                    width="medium"
                ),
                "quantity": st.column_config.NumberColumn(
                    "Qty",
                    min_value=1,
                    max_value=100,
                    step=1,
                    width="small"
                ),
                "price": st.column_config.NumberColumn(
                    "Unit Cost ($)",
                    disabled=True,
                    format="$%.2f",
                    width="small"
                )
            },
            hide_index=True,
            use_container_width=True
        )
        
        # Update session state based on user edits
        updated_items = []
        for idx, row in edited_df.iterrows():
            updated_items.append({
                "selected": bool(row["selected"]),
                "sku": row["sku"],
                "oem_number": row["oem_number"],
                "description": row["description"],
                "type": row["type"],
                "vendor": row["vendor"],
                "quantity": int(row["quantity"]),
                "price": float(row["price"])
            })
        st.session_state["bom_items"] = updated_items
        
        # Calculate totals for active/checked items
        total_parts = sum(item["quantity"] for item in updated_items if item["selected"])
        total_cost = sum(item["quantity"] * item["price"] for item in updated_items if item["selected"])
        
        # Display Totals Panel
        st.markdown(f"""
        <div class="glass-card" style="margin-top: 20px; padding: 20px 30px; display: flex; justify-content: space-between; align-items: center; border-color: rgba(16,185,129,0.3);">
            <div>
                <div class="label-muted">Active Parts Count</div>
                <div class="value-highlight" style="font-size: 1.8rem; color: #60a5fa;">{total_parts} Items</div>
            </div>
            <div style="text-align: right;">
                <div class="label-muted">Total Calculated Cost</div>
                <div class="price-text" style="font-size: 2.4rem;">${total_cost:,.2f}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # CSV Export Action
        csv_data = edited_df[edited_df["selected"] == True].to_csv(index=False)
        col_actions_2.download_button(
            label="📥 Export BOM to CSV",
            data=csv_data,
            file_name="assembled_parts_bom.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:
        st.markdown("""
        <div style="text-align: center; padding: 60px 20px; border: 2px dashed rgba(255,255,255,0.08); border-radius: 16px;">
            <h3 style="color: #64748b; font-weight: 300;">Your Bill of Materials (BOM) is empty</h3>
            <p style="color: #475569; font-size: 0.9rem;">Upload a part photo in the 'Real-Time Detection Arena' to auto-populate lines, or search catalog and add items manually using the sidebar.</p>
        </div>
        """, unsafe_allow_html=True)

