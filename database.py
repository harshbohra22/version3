import sqlite3
import json
import os

DATABASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts_catalog.db")

def get_connection():
    """Returns a connection to the SQLite parts database."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def initialize_database():
    """Creates the database schema and seeds the catalog with 25 premium parts if empty."""
    conn = get_connection()
    cursor = conn.cursor()

    # Create Parts Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS parts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sku TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            brand TEXT NOT NULL,
            oem_number TEXT NOT NULL,
            price REAL NOT NULL,
            compatibility TEXT NOT NULL, -- JSON list of compatible vehicles
            description TEXT NOT NULL,
            stock INTEGER NOT NULL,
            specifications TEXT NOT NULL -- JSON dict of technical specs
        )
    """)
    conn.commit()

    # Check if already seeded
    cursor.execute("SELECT COUNT(*) FROM parts")
    count = cursor.fetchone()[0]

    if count == 0:
        print("Database is empty. Seeding catalog with 25 premium parts...")
        parts_seed = [
            # ==================== 1. GASKETS ====================
            {
                "sku": "GSK-TY-11213",
                "name": "Valve Cover Gasket",
                "category": "gasket",
                "brand": "Toyota Genuine",
                "oem_number": "11213-0C011",
                "price": 28.99,
                "compatibility": json.dumps(["Toyota Tacoma 2.7L (2005-2021)", "Toyota 4Runner 2.7L (2010)"]),
                "description": "High-temperature resistant synthetic rubber valve cover gasket, prevents motor oil leaks into the spark plug wells.",
                "stock": 42,
                "specifications": json.dumps({"Material": "ACM Rubber", "Thickness": "4.5 mm", "Direct Fit": "Yes", "Heat Resistance": "Up to 150°C"})
            },
            {
                "sku": "GSK-HD-12030",
                "name": "Valve Cover Gasket Set",
                "category": "gasket",
                "brand": "Honda Genuine",
                "oem_number": "12030-PNC-000",
                "price": 34.50,
                "compatibility": json.dumps(["Honda Civic 2.0L (2002-2015)", "Honda CR-V 2.4L (2002-2009)", "Acura RSX 2.0L (2002-2006)"]),
                "description": "OEM valve cover gasket set complete with spark plug tube seals and grommets for K-series engines.",
                "stock": 31,
                "specifications": json.dumps({"Material": "Fluorocarbon Rubber", "Includes Seals": "Yes", "Grommets Included": "4 pcs", "Engine Code": "K20/K24"})
            },
            {
                "sku": "GSK-SB-11044",
                "name": "Cylinder Head Gasket",
                "category": "gasket",
                "brand": "Subaru Genuine",
                "oem_number": "11044AA642",
                "price": 49.95,
                "compatibility": json.dumps(["Subaru Outback 2.5L (2000-2009)", "Subaru Forester 2.5L (1999-2009)", "Subaru Impreza 2.5L (1999-2011)"]),
                "description": "Multi-Layer Steel (MLS) cylinder head gasket designed for the EJ25 engine to prevent head gasket failures.",
                "stock": 25,
                "specifications": json.dumps({"Material": "Multi-Layer Steel (MLS)", "Thickness": "0.7 mm", "Bore Diameter": "101 mm", "Engine Code": "EJ25"})
            },
            {
                "sku": "GSK-FD-MS970",
                "name": "Intake Manifold Gasket Set",
                "category": "gasket",
                "brand": "Fel-Pro",
                "oem_number": "MS97083",
                "price": 41.25,
                "compatibility": json.dumps(["Ford F-150 5.0L V8 (2011-2020)", "Ford Mustang 5.0L V8 (2011-2020)"]),
                "description": "Premium intake manifold gasket set featuring PermaDry technology for an airtight and reliable seal.",
                "stock": 19,
                "specifications": json.dumps({"Material": "Molded Rubber / Plastic", "Port Style": "Oval", "Includes Upper": "Yes", "Includes Lower": "Yes"})
            },
            {
                "sku": "GSK-CH-VS505",
                "name": "Valve Cover Gasket Set",
                "category": "gasket",
                "brand": "Fel-Pro",
                "oem_number": "VS50504R1",
                "price": 24.99,
                "compatibility": json.dumps(["Chevrolet Silverado 1500 5.3L V8 (1999-2013)", "GMC Sierra 1500 5.3L V8 (1999-2013)", "Chevrolet Tahoe 5.3L (2000-2014)"]),
                "description": "Heavy-duty replacement valve cover gaskets designed to withstand high engine heat cycle expansions.",
                "stock": 55,
                "specifications": json.dumps({"Material": "Premium Silicone", "Color": "Blue", "Grommets Included": "Yes", "Engine Family": "GM LS Gen III/IV"})
            },

            # ==================== 2. OIL FILTERS ====================
            {
                "sku": "FIL-M1-110A",
                "name": "Extended Performance Oil Filter",
                "category": "oil_filter",
                "brand": "Mobil 1",
                "oem_number": "M1-110A",
                "price": 14.99,
                "compatibility": json.dumps(["Honda Accord (2000-2023)", "Nissan Altima (2002-2022)", "Subaru WRX (2015-2021)"]),
                "description": "Premium synthetic blend media oil filter offering up to 20,000 miles of advanced engine protection.",
                "stock": 120,
                "specifications": json.dumps({"Filtration Efficiency": "99% at 20 microns", "Media Material": "Synthetic Fiber", "Max Pressure": "300 PSI", "Anti-Drainback Valve": "Yes (Silicone)"})
            },
            {
                "sku": "FIL-FR-7317",
                "name": "Extra Guard Spin-On Oil Filter",
                "category": "oil_filter",
                "brand": "Fram",
                "oem_number": "PH7317",
                "price": 7.49,
                "compatibility": json.dumps(["Honda Civic (2001-2022)", "Nissan Rogue (2008-2021)", "Subaru Forester (2009-2022)"]),
                "description": "The perfect balance of dirt-trapping efficiency and cost, designed for conventional and synthetic blend motor oils.",
                "stock": 200,
                "specifications": json.dumps({"Filtration Efficiency": "95% at 20 microns", "Media Material": "Cellulose/Glass Blend", "SureGrip Coating": "Yes", "Anti-Drainback Valve": "Yes (Nitrile)"})
            },
            {
                "sku": "FIL-BS-3330",
                "name": "Premium Filtech Oil Filter",
                "category": "oil_filter",
                "brand": "Bosch",
                "oem_number": "3330",
                "price": 9.99,
                "compatibility": json.dumps(["Toyota Camry (1990-2018)", "Toyota RAV4 (1996-2018)", "Lexus RX350 (2007-2015)"]),
                "description": "Utilizes Bosch exclusive Filtech technology to screen out more harmful contaminants for ultimate engine protection.",
                "stock": 85,
                "specifications": json.dumps({"Filtration Efficiency": "99% at 20 microns", "Media Material": "Filtech Media Blend", "Housing Material": "Steel Heavy Gauge", "Bypass Valve": "Yes (Spring loaded)"})
            },
            {
                "sku": "FIL-WX-5134",
                "name": "Wix Premium Spin-On Oil Filter",
                "category": "oil_filter",
                "brand": "Wix",
                "oem_number": "51348",
                "price": 11.25,
                "compatibility": json.dumps(["Toyota Highlander (2001-2016)", "Ford Escape (2001-2012)", "Jeep Cherokee (1990-2001)"]),
                "description": "High-durability filter built for severe driving conditions, incorporating premium pleated paper filter media.",
                "stock": 94,
                "specifications": json.dumps({"Filtration Efficiency": "98% at 20 microns", "Media Material": "Enhanced Cellulose", "Gasket Type": "Nitrile Rubber", "Thread Size": "3/4-16 in"})
            },
            {
                "sku": "FIL-RP-1028",
                "name": "Extended Life Synthetic Oil Filter",
                "category": "oil_filter",
                "brand": "Royal Purple",
                "oem_number": "10-2808",
                "price": 16.99,
                "compatibility": json.dumps(["Chevrolet Silverado 1500 (2007-2022)", "GMC Sierra 1500 (2007-2022)", "Chevrolet Tahoe (2007-2021)"]),
                "description": "100% synthetic micro-glass media filter with heavy-duty structural components for extreme performance.",
                "stock": 48,
                "specifications": json.dumps({"Filtration Efficiency": "99% at 25 microns", "Media Material": "100% Synthetic Micro-Glass", "Shell Thickness": "Heavy Duty", "Bypass Valve Pressure": "11-17 PSI"})
            },

            # ==================== 3. BRAKE PADS ====================
            {
                "sku": "BRK-AK-ACT9",
                "name": "ProACT Ultra-Premium Ceramic Brake Pads",
                "category": "brake_pad",
                "brand": "Akebono",
                "oem_number": "ACT905",
                "price": 54.99,
                "compatibility": json.dumps(["Toyota Camry (2002-2020)", "Toyota Corolla (2003-2019)", "Lexus ES350 (2007-2018)"]),
                "description": "Ultra-quiet ceramic brake pads that virtually eliminate brake dust and noise, restoring original braking feel.",
                "stock": 62,
                "specifications": json.dumps({"Material": "Ultra-Premium Ceramic", "Position": "Front Axle", "Dust Rating": "Very Low", "Shims": "Multi-layer Stainless Steel"})
            },
            {
                "sku": "BRK-BS-BP12",
                "name": "QuietCast Premium Ceramic Brake Pads",
                "category": "brake_pad",
                "brand": "Bosch",
                "oem_number": "BP1212",
                "price": 46.50,
                "compatibility": json.dumps(["Honda Accord (2008-2022)", "Honda Civic (2012-2021)", "Acura TSX (2009-2014)"]),
                "description": "Premium copper-free ceramic formulation featuring rubber core shims to ensure ultra-quiet operation.",
                "stock": 78,
                "specifications": json.dumps({"Material": "Copper-Free Ceramic", "Position": "Front Axle", "Shims Included": "Yes (Rubber Core)", "Hardware Kit": "Included"})
            },
            {
                "sku": "BRK-BM-P830",
                "name": "Premium Ceramic Low-Dust Brake Pads",
                "category": "brake_pad",
                "brand": "Brembo",
                "oem_number": "P83085N",
                "price": 68.00,
                "compatibility": json.dumps(["Lexus IS250 (2006-2015)", "Lexus IS350 (2006-2015)", "Toyota Avalon (2005-2018)"]),
                "description": "High performance ceramic pads designed by Brembo to optimize thermal dispersion, stopping power, and low wear.",
                "stock": 35,
                "specifications": json.dumps({"Material": "Advanced Ceramic", "Position": "Front Axle", "Friction Level": "Class GG", "Wear Indicator": "Acoustic Sensors"})
            },
            {
                "sku": "BRK-WG-QS13",
                "name": "QuickStop Ceramic Brake Pads",
                "category": "brake_pad",
                "brand": "Wagner",
                "oem_number": "QS1363",
                "price": 38.99,
                "compatibility": json.dumps(["Ford F-150 (2009-2020)", "Ford Expedition (2009-2020)", "Lincoln Navigator (2009-2020)"]),
                "description": "OE post-cured formulation for consistent friction performance throughout the entire lifespan of the brake pad.",
                "stock": 47,
                "specifications": json.dumps({"Material": "Ceramic", "Position": "Rear Axle", "Noise Dampening": "OE-Style Shims", "Certification": "ECE R90 Certified"})
            },
            {
                "sku": "BRK-PS-Z23E",
                "name": "Z23 Evolution Sport Carbon-Fiber Ceramic Pads",
                "category": "brake_pad",
                "brand": "PowerStop",
                "oem_number": "Z23-1421",
                "price": 62.20,
                "compatibility": json.dumps(["Chevrolet Camaro (2010-2021)", "Chevrolet Corvette (2005-2013)", "Cadillac CTS (2008-2014)"]),
                "description": "Carbon-fiber infused ceramic formula for severe-duty performance and aggressive muscle car stopping power.",
                "stock": 29,
                "specifications": json.dumps({"Material": "Carbon-Fiber Ceramic", "Position": "Front Axle", "Dust Rating": "Low Dust", "Thermal Heat Range": "Up to 500°C"})
            },

            # ==================== 4. AIR FILTERS ====================
            {
                "sku": "AIR-WX-4901",
                "name": "Premium Engine Air Filter",
                "category": "air_filter",
                "brand": "Wix",
                "oem_number": "49010",
                "price": 18.99,
                "compatibility": json.dumps(["Toyota RAV4 (2013-2018)", "Toyota Camry 2.5L (2012-2017)", "Lexus ES300h (2013-2018)"]),
                "description": "High-capacity air filter designed to capture fine dust particles and pollen while maintaining optimal engine airflow.",
                "stock": 70,
                "specifications": json.dumps({"Media Material": "Phenolic-Impregnated Cellulose", "Gasket Material": "Polyurethane Foam", "Filter Shape": "Panel", "Pleat Count": "48"})
            },
            {
                "sku": "AIR-KN-3323",
                "name": "Reusable Performance Engine Air Filter",
                "category": "air_filter",
                "brand": "K&N",
                "oem_number": "33-2304",
                "price": 49.99,
                "compatibility": json.dumps(["Honda Civic 1.8L (2006-2011)"]),
                "description": "Washable and reusable oiled cotton gauze air filter, engineered to increase horsepower and acceleration.",
                "stock": 40,
                "specifications": json.dumps({"Media Material": "Oiled Cotton Gauze", "Layers": "4 Layers", "Washable": "Yes", "Warranty": "Million Mile Limited"})
            },
            {
                "sku": "AIR-FR-1016",
                "name": "Extra Guard Rigid Panel Air Filter",
                "category": "air_filter",
                "brand": "Fram",
                "oem_number": "CA10165",
                "price": 12.50,
                "compatibility": json.dumps(["Ford Fusion 2.5L (2010-2020)", "Lincoln MKZ 2.0L Hybrid (2013-2020)"]),
                "description": "Designed with advanced filtration media to provide 2x the engine protection of standard commercial filters.",
                "stock": 105,
                "specifications": json.dumps({"Media Material": "Multi-fiber Media Blend", "Frame Style": "Rigid Plastic Frame", "Height": "1.75 in", "Length": "11.2 in"})
            },
            {
                "sku": "AIR-EP-GP07",
                "name": "Premium Engine Air Filter",
                "category": "air_filter",
                "brand": "EPAuto",
                "oem_number": "GP075",
                "price": 9.99,
                "compatibility": json.dumps(["Hyundai Elantra 2.0L (2011-2016)", "Kia Forte 2.0L (2014-2018)"]),
                "description": "Direct drop-in replacement air filter engineered to improve fuel mileage and airflow engine combustion efficiency.",
                "stock": 150,
                "specifications": json.dumps({"Media Material": "Synthetic Fiber Grid", "Reinforcement": "Wire Mesh Support", "Length": "9.9 in", "Width": "5.3 in"})
            },
            {
                "sku": "AIR-AC-A318",
                "name": "ACDelco Gold Engine Air Filter",
                "category": "air_filter",
                "brand": "ACDelco",
                "oem_number": "A3181C",
                "price": 22.40,
                "compatibility": json.dumps(["Chevrolet Silverado 1500 (2007-2013)", "GMC Sierra 1500 (2007-2013)", "Chevrolet Tahoe 5.3L (2007-2014)"]),
                "description": "Professional-grade engine air filter with a tight seal to ensure unfiltered air does not bypass the engine combustion chamber.",
                "stock": 58,
                "specifications": json.dumps({"Media Material": "Embossed Paper Pleated", "Gasket Type": "Soft Plasti-gasket", "Length": "12.8 in", "Width": "9.8 in"})
            },

            # ==================== 5. SPARK PLUGS ====================
            {
                "sku": "SPK-NG-LFR6",
                "name": "Laser Iridium Spark Plug",
                "category": "spark_plug",
                "brand": "NGK",
                "oem_number": "LFR6AIX-11",
                "price": 10.99,
                "compatibility": json.dumps(["Toyota Tacoma 4.0L V6 (2005-2015)", "Subaru Outback 2.5L (2005-2009)", "Yamaha WaveRunner GP1300R"]),
                "description": "Features laser welded iridium center electrode tip and a platinum ground electrode for maximum ignitability and long life.",
                "stock": 240,
                "specifications": json.dumps({"Electrode Tip": "Iridium", "Ground Electrode": "Platinum Pad", "Thread Size": "14 mm", "Reach": "26.5 mm (1.04 in)", "Gap": "1.1 mm (0.044 in)"})
            },
            {
                "sku": "SPK-DN-IK20",
                "name": "Iridium Power Spark Plug",
                "category": "spark_plug",
                "brand": "Denso",
                "oem_number": "IK20TT",
                "price": 8.50,
                "compatibility": json.dumps(["Honda Civic 1.8L (2006-2015)", "Mazda 3 2.0L (2004-2013)", "Toyota Corolla 1.8L (1998-2008)"]),
                "description": "Equipped with the world's smallest 0.4mm iridium center electrode and a 0.7mm platinum ground needle for low firing voltage.",
                "stock": 300,
                "specifications": json.dumps({"Electrode Tip": "0.4mm Iridium", "Ground Needle": "0.7mm Platinum", "Thread Size": "14 mm", "Reach": "19 mm (0.75 in)", "Gap": "1.0 mm (0.040 in)"})
            },
            {
                "sku": "SPK-BS-FR7K",
                "name": "Double Iridium Spark Plug",
                "category": "spark_plug",
                "brand": "Bosch",
                "oem_number": "FR7KPP33U+",
                "price": 7.99,
                "compatibility": json.dumps(["Volkswagen Jetta 2.0T (2006-2018)", "Audi A4 2.0T (2005-2016)", "Volkswagen Golf 2.0T (2006-2019)"]),
                "description": "Double iridium firing pin and ground laser weld technology provides 4x longer service life compared to standard copper plugs.",
                "stock": 180,
                "specifications": json.dumps({"Electrode Tip": "Double Iridium", "Hex Size": "5/8 in (16 mm)", "Thread Pitch": "1.25 mm", "Reach": "19 mm", "Gap": "0.8 mm (0.032 in)"})
            },
            {
                "sku": "SPK-MC-SP54",
                "name": "Motorcraft Double Platinum Spark Plug",
                "category": "spark_plug",
                "brand": "Motorcraft",
                "oem_number": "SP-546",
                "price": 9.25,
                "compatibility": json.dumps(["Ford F-150 5.4L Triton V8 (2004-2010)", "Ford Expedition 5.4L V8 (2005-2014)", "Lincoln Navigator 5.4L V8 (2005-2014)"]),
                "description": "Genuine Ford replacement spark plug specifically designed to eliminate carbon buildup issues in Triton 3-valve engines.",
                "stock": 160,
                "specifications": json.dumps({"Electrode Tip": "Double Platinum", "Ground Shield": "Steel Extended", "Hex Size": "9/16 in", "Seat Type": "Tapered", "Gap": "1.15 mm"})
            },
            {
                "sku": "SPK-CH-9001",
                "name": "Champion Iridium Spark Plug",
                "category": "spark_plug",
                "brand": "Champion",
                "oem_number": "9001",
                "price": 6.99,
                "compatibility": json.dumps(["Jeep Wrangler 3.6L V6 (2012-2020)", "Dodge Ram 1500 5.7L Hemi V8 (2009-2021)", "Chrysler 300 3.6L (2011-2020)"]),
                "description": "Iridium center electrode with exclusive Heat-Active alloy to stabilize operating temperatures under severe stress loads.",
                "stock": 250,
                "specifications": json.dumps({"Electrode Tip": "Iridium", "Alloy Type": "Heat-Active Alloy", "Thread Size": "12 mm", "Reach": "26.5 mm", "Gap": "1.1 mm"})
            }
        ]

        for p in parts_seed:
            cursor.execute("""
                INSERT INTO parts (sku, name, category, brand, oem_number, price, compatibility, description, stock, specifications)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                p["sku"], p["name"], p["category"], p["brand"], p["oem_number"],
                p["price"], p["compatibility"], p["description"], p["stock"], p["specifications"]
            ))
        conn.commit()
        print(f"Successfully seeded {len(parts_seed)} auto parts into database.")
    else:
        print(f"Database already initialized with {count} parts.")

    conn.close()

def get_all_parts():
    """Retrieves all parts from the database."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM parts")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_parts_by_category(category):
    """Retrieves parts filtered by broad category."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM parts WHERE category = ?", (category,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_part_by_id(part_id):
    """Retrieves a single part details by its ID."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM parts WHERE id = ?", (part_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_part_by_sku(sku):
    """Retrieves a single part details by its SKU."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM parts WHERE sku = ?", (sku,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

if __name__ == "__main__":
    # Test initialization
    initialize_database()
    parts = get_all_parts()
    print(f"Total parts in catalog: {len(parts)}")
