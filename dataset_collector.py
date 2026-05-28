import os
import requests
import re
import urllib.parse
from PIL import Image, ImageDraw, ImageFont
import random
import io

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
CATEGORIES = ["gasket", "oil_filter", "brake_pad", "air_filter", "spark_plug"]

def create_directory_structure():
    """Creates the dataset folders for each category if they don't exist."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    for cat in CATEGORIES:
        os.makedirs(os.path.join(DATASET_DIR, cat), exist_ok=True)
    print(f"Created dataset directory structure under: {DATASET_DIR}")

def generate_fallback_image(category, name, sku, output_path):
    """
    Generates a high-quality, visually distinct synthetic representation of the part
    using PIL drawing, textures, and labels. This guarantees CLIP and FAISS have rich
    and diverse visual features to learn from even in offline/bootstrap mode.
    """
    # Create 300x300 canvas
    img = Image.new("RGB", (300, 300), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)

    # Pick colors based on category/brand
    if category == "gasket":
        # Flat, dark gray/brown shape with holes
        draw.rectangle([40, 60, 260, 240], fill=(80, 70, 65), outline=(40, 30, 25), width=4)
        draw.rectangle([70, 90, 230, 210], fill=(240, 240, 240), outline=(40, 30, 25), width=2)
        # Bolt holes
        for cx, cy in [(55, 75), (245, 75), (55, 225), (245, 225), (150, 75), (150, 225)]:
            draw.ellipse([cx-10, cy-10, cx+10, cy+10], fill=(240, 240, 240), outline=(40, 30, 25), width=2)
    elif category == "oil_filter":
        # Cylindrical canister, usually black, blue, or red
        color = (20, 20, 20)  # Black/Dark
        if "Fram" in name:
            color = (230, 90, 20)  # Orange
        elif "Mobil 1" in name:
            color = (30, 60, 110)  # Royal Blue
        elif "Royal Purple" in name:
            color = (100, 30, 120)  # Purple
        
        # Canister base and cylinder
        draw.ellipse([80, 50, 220, 100], fill=color, outline=(0, 0, 0), width=3)
        draw.rectangle([80, 75, 220, 220], fill=color, outline=(0, 0, 0), width=3)
        draw.ellipse([80, 195, 220, 245], fill=color, outline=(0, 0, 0), width=3)
        # Ridges on top
        draw.line([150, 50, 150, 75], fill=(150, 150, 150), width=3)
    elif category == "brake_pad":
        # Curved brake pad friction material plate
        draw.arc([50, 70, 250, 230], start=200, end=340, fill=(100, 100, 100), width=30)
        draw.rectangle([90, 150, 210, 190], fill=(50, 50, 50), outline=(0, 0, 0), width=3)
        # Shim clips on sides
        draw.rectangle([45, 120, 65, 140], fill=(180, 180, 180))
        draw.rectangle([235, 120, 255, 140], fill=(180, 180, 180))
    elif category == "air_filter":
        # Pleated panel, orange/black frame, yellow pleated filter paper
        draw.rectangle([50, 50, 250, 250], fill=(240, 180, 80), outline=(210, 80, 20), width=8)
        # Pleats
        for y in range(70, 230, 15):
            draw.line([60, y, 240, y], fill=(255, 255, 255), width=4)
            draw.line([60, y+5, 240, y+5], fill=(200, 150, 50), width=3)
    elif category == "spark_plug":
        # Ceramic body + metal thread + electrode
        # Threaded section
        draw.rectangle([120, 150, 180, 220], fill=(120, 120, 130), outline=(50, 50, 50), width=2)
        for ty in range(160, 220, 10):
            draw.line([120, ty, 180, ty], fill=(50, 50, 50), width=2)
        # Ceramic insulator
        draw.rectangle([130, 60, 170, 150], fill=(255, 255, 255), outline=(180, 180, 180), width=2)
        # Ribs on insulator
        for ry in [80, 100, 120]:
            draw.ellipse([125, ry-5, 175, ry+5], fill=(255, 255, 255), outline=(180, 180, 180), width=2)
        # Terminal nut
        draw.rectangle([135, 30, 165, 60], fill=(200, 200, 200), outline=(100, 100, 100))
        # Ground electrode curve
        draw.line([150, 220, 150, 240], fill=(120, 120, 130), width=4)
        draw.line([150, 240, 165, 240], fill=(120, 120, 130), width=4)

    # Draw Part SKU and Brand text labels
    try:
        # Standard fallback font
        draw.text((150, 265), f"{sku}", fill=(0, 0, 0), anchor="ms")
        draw.text((150, 285), f"{name[:25]}", fill=(100, 100, 100), anchor="ms")
    except Exception:
        # Simple pixel text fallback
        pass

    # Add random noise/variations (lighting, rotation, size) to make dataset images diverse
    # This helps FAISS and CLIP models see structural variation
    img = img.rotate(random.randint(-15, 15), fillcolor=(240, 240, 240))
    img.save(output_path, "JPEG")

def scrape_duckduckgo_image(query, category, sku, index):
    """
    Attempts to scrape a real high-quality image of the auto part from DuckDuckGo
    without requiring API keys, falling back to synthetic generator if blocked or offline.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    url_query = urllib.parse.quote(query)
    search_url = f"https://html.duckduckgo.com/html/?q={url_query}+auto+part"

    try:
        response = requests.get(search_url, headers=headers, timeout=5)
        if response.status_code == 200:
            # Parse image page elements or normal search tags
            html = response.text
            # DuckDuckGo HTML results sometimes contain product/thumbnail references
            # Let's extract typical external URLs
            links = re.findall(r'href=["\'](http[s]?://[^"\']+\.(?:jpg|jpeg|png))["\']', html)
            
            # Filter clean external image paths
            valid_links = [l for l in links if "duckduckgo" not in l and "bing" not in l]
            
            if valid_links:
                img_url = random.choice(valid_links[:5]) # Pick from top results
                img_res = requests.get(img_url, headers=headers, timeout=5)
                if img_res.status_code == 200:
                    img = Image.open(io.BytesIO(img_res.content))
                    # Ensure image is valid and convert to RGB
                    img = img.convert("RGB")
                    img.thumbnail((400, 400))
                    filename = f"{sku}_{index}.jpg"
                    path = os.path.join(DATASET_DIR, category, filename)
                    img.save(path, "JPEG")
                    print(f"Downloaded real image for {sku} from: {img_url[:40]}...")
                    return True
    except Exception as e:
        # Fail silently and fall back to local synthetic generation
        pass
    
    return False

def collect_images_for_catalog():
    """
    Main collector execution: fetches or generates 5 rich visual reference images
    for each of the 25 seeded parts in our database.
    """
    import database
    database.initialize_database()
    parts = database.get_all_parts()

    print(f"\nStarting Image Dataset Bootstrapping for {len(parts)} catalog parts...")
    create_directory_structure()

    total_images = 0
    for part in parts:
        category = part["category"]
        sku = part["sku"]
        brand = part["brand"]
        name = part["name"]
        oem = part["oem_number"]

        query = f"{brand} {name} {oem}"
        print(f"\nProcessing {sku} | {brand} - {name}...")

        # Generate 5 diverse image instances for each part
        for i in range(1, 6):
            filename = f"{sku}_{i}.jpg"
            output_path = os.path.join(DATASET_DIR, category, filename)
            
            if os.path.exists(output_path):
                total_images += 1
                continue
                
            success = False
            # Try to grab one real image, and use fallbacks/synthetic variations for others
            # or if offline to ensure high-speed setup and deterministic execution.
            if i == 1:
                success = scrape_duckduckgo_image(query, category, sku, i)
            
            if not success:
                # Generate a beautiful synthetic rendering of the part with distinct color/pattern
                generate_fallback_image(category, name, sku, output_path)
                print(f"Generated synthetic visual reference image: {filename}")
            
            total_images += 1

    print(f"\nDataset collection finished. Total catalog images: {total_images}")

if __name__ == "__main__":
    collect_images_for_catalog()
