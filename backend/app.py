"""
PlantGuard - Smart Agriculture Assistant
Flask REST API - Marketplace + ML + Vision
"""

import hashlib
import json
import os
import secrets
import sqlite3
import sys
import urllib.request
import urllib.parse
from datetime import datetime, timedelta
from functools import wraps

from flask import Flask, g, jsonify, request
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

from ml_pipeline.yield_predictor import CropFeatures  # noqa: E402
from ml_pipeline.yield_predictor import YieldPredictor  # noqa: E402
from vision.disease_detector import scan_uploaded_image  # noqa: E402

app = Flask(__name__)
CORS(app)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-in-prod")

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agri.db")


# ---------------------------------------------------------------------------
# Database Schema
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    UNIQUE NOT NULL,
    email         TEXT    UNIQUE NOT NULL,
    password_hash TEXT    NOT NULL,
    role          TEXT    DEFAULT 'farmer',
    location      TEXT,
    farm_size     REAL,
    bio           TEXT,
    verified      INTEGER DEFAULT 0,
    created_at    TEXT    DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS tokens (
    token      TEXT    PRIMARY KEY,
    user_id    INTEGER NOT NULL,
    created_at TEXT    DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS crops (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    farmer_id       INTEGER NOT NULL,
    crop_type       TEXT    NOT NULL,
    variety         TEXT,
    field_name      TEXT,
    area_hectares   REAL,
    planting_date   TEXT,
    soil_type       TEXT,
    irrigation_type TEXT,
    location        TEXT,
    created_at      TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(farmer_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS listings (
    id            TEXT    PRIMARY KEY,
    farmer_id     INTEGER NOT NULL,
    title         TEXT    NOT NULL,
    crop_type     TEXT    NOT NULL,
    quantity_tons REAL    NOT NULL,
    price_per_ton REAL    NOT NULL,
    currency      TEXT    DEFAULT 'USD',
    harvest_date  TEXT,
    quality_grade TEXT,
    description   TEXT,
    status        TEXT    DEFAULT 'active',
    location      TEXT,
    certifications TEXT   DEFAULT '[]',
    views_count   INTEGER DEFAULT 0,
    created_at    TEXT    DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(farmer_id) REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS orders (
    id               TEXT    PRIMARY KEY,
    listing_id       TEXT    NOT NULL,
    buyer_id         INTEGER NOT NULL,
    quantity_tons    REAL    NOT NULL,
    agreed_price     REAL    NOT NULL,
    total_amount     REAL    NOT NULL,
    status           TEXT    DEFAULT 'pending',
    notes            TEXT,
    delivery_address TEXT,
    placed_at        TEXT    DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(listing_id) REFERENCES listings(id),
    FOREIGN KEY(buyer_id)   REFERENCES users(id)
);

CREATE TABLE IF NOT EXISTS predictions (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    farmer_id          INTEGER NOT NULL,
    crop_type          TEXT,
    predicted_yield    REAL,
    confidence         REAL,
    lower_bound        REAL,
    upper_bound        REAL,
    recommendations    TEXT,
    feature_importance TEXT,
    model_version      TEXT,
    created_at         TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS disease_scans (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    farmer_id          INTEGER,
    severity           TEXT,
    total_affected_pct REAL,
    diseases           TEXT,
    recommendations    TEXT,
    processing_ms      REAL,
    annotated_image    TEXT,
    scanned_at         TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(e=None):
    db = g.pop("db", None)
    if db:
        db.close()


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.executescript(SCHEMA)
    db.commit()
    _seed_demo_data(db)
    db.close()
    print("  Database initialised at %s" % DB_PATH)


def _seed_demo_data(db):
    if db.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0:
        return

    users = [
        (
            "ramesh_farmer",
            "ramesh@farm.com",
            _hash("demo123"),
            "farmer",
            "Punjab, India",
            12.5,
        ),
        (
            "sarah_buyer",
            "sarah@agri.co",
            _hash("demo123"),
            "buyer",
            "Mumbai, India",
            None,
        ),
        (
            "carlos_grower",
            "carlos@finca.mx",
            _hash("demo123"),
            "farmer",
            "Jalisco, Mexico",
            8.0,
        ),
        (
            "amina_trade",
            "amina@trade.ng",
            _hash("demo123"),
            "buyer",
            "Lagos, Nigeria",
            None,
        ),
    ]
    db.executemany(
        "INSERT INTO users "
        "(username,email,password_hash,role,location,farm_size) "
        "VALUES (?,?,?,?,?,?)",
        users,
    )
    db.commit()

    listings = [
        (
            "lst-001",
            1,
            "Premium Basmati Rice - Punjab Harvest",
            "rice",
            45.0,
            380.0,
            "USD",
            "2025-02-15",
            "Grade A",
            "Freshly harvested long-grain basmati, pesticide-free.",
            "Punjab, India",
            '["organic"]',
        ),
        (
            "lst-002",
            3,
            "Yellow Corn - Jalisco Fields",
            "corn",
            120.0,
            195.0,
            "USD",
            "2025-01-20",
            "Grade B",
            "Non-GMO yellow corn, suitable for feed and processing.",
            "Jalisco, Mexico",
            "[]",
        ),
        (
            "lst-003",
            1,
            "Whole Wheat - Winter Harvest",
            "wheat",
            200.0,
            260.0,
            "USD",
            "2025-03-01",
            "Grade A",
            "Hard red winter wheat, protein content 12%+.",
            "Punjab, India",
            '["fair-trade"]',
        ),
        (
            "lst-004",
            3,
            "Cherry Tomatoes - Greenhouse Grown",
            "tomato",
            8.5,
            1200.0,
            "USD",
            "2025-01-10",
            "Premium",
            "Vine-ripened cherry tomatoes, year-round supply.",
            "Jalisco, Mexico",
            '["organic","fair-trade"]',
        ),
    ]
    db.executemany(
        "INSERT INTO listings "
        "(id,farmer_id,title,crop_type,quantity_tons,price_per_ton,"
        "currency,harvest_date,quality_grade,description,location,certifications) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        listings,
    )
    db.commit()
    print("  Demo data seeded (4 users, 4 listings)")


# ---------------------------------------------------------------------------
# Auth Helpers
# ---------------------------------------------------------------------------


def _hash(pw):
    return hashlib.sha256(pw.encode()).hexdigest()


def _gen_token():
    return secrets.token_hex(32)


def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get("Authorization", "").replace("Bearer ", "").strip()
        if not token:
            return jsonify({"error": "Missing Authorization header"}), 401
        db = get_db()
        row = db.execute(
            "SELECT u.* FROM users u " "JOIN tokens t ON u.id=t.user_id WHERE t.token=?",
            (token,),
        ).fetchone()
        if not row:
            return jsonify({"error": "Invalid or expired token"}), 401
        g.user = dict(row)
        return f(*args, **kwargs)

    return decorated


# ---------------------------------------------------------------------------
# Auth Routes
# ---------------------------------------------------------------------------


@app.post("/api/auth/register")
def register():
    data = request.get_json(silent=True) or {}
    for field in ("username", "email", "password", "role"):
        if not data.get(field):
            return jsonify({"error": "Missing field: %s" % field}), 400

    db = get_db()
    try:
        db.execute(
            "INSERT INTO users "
            "(username,email,password_hash,role,location,farm_size,bio) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                data["username"],
                data["email"],
                _hash(data["password"]),
                data["role"],
                data.get("location", ""),
                data.get("farm_size"),
                data.get("bio", ""),
            ),
        )
        db.commit()
    except sqlite3.IntegrityError:
        return jsonify({"error": "Username or email already exists"}), 409

    user = db.execute("SELECT * FROM users WHERE username=?", (data["username"],)).fetchone()
    token = _gen_token()
    db.execute("INSERT INTO tokens (token,user_id) VALUES (?,?)", (token, user["id"]))
    db.commit()
    return jsonify({"token": token, "user": _user_dict(user)}), 201


@app.post("/api/auth/login")
def login():
    data = request.get_json(silent=True) or {}
    db = get_db()
    user = db.execute(
        "SELECT * FROM users " "WHERE (username=? OR email=?) AND password_hash=?",
        (
            data.get("username", ""),
            data.get("username", ""),
            _hash(data.get("password", "")),
        ),
    ).fetchone()
    if not user:
        return jsonify({"error": "Invalid credentials"}), 401
    token = _gen_token()
    db.execute("INSERT INTO tokens (token,user_id) VALUES (?,?)", (token, user["id"]))
    db.commit()
    return jsonify({"token": token, "user": _user_dict(user)})


# ---------------------------------------------------------------------------
# Marketplace Routes
# ---------------------------------------------------------------------------


@app.get("/api/listings")
def get_listings():
    db = get_db()
    args = request.args
    query = (
        "SELECT l.*, u.username AS farmer_name, "
        "u.location AS farmer_location, u.verified "
        "FROM listings l JOIN users u ON l.farmer_id=u.id "
        "WHERE l.status='active'"
    )
    params = []

    if args.get("crop_type"):
        query += " AND l.crop_type=?"
        params.append(args["crop_type"])
    if args.get("max_price"):
        query += " AND l.price_per_ton<=?"
        params.append(float(args["max_price"]))
    if args.get("min_qty"):
        query += " AND l.quantity_tons>=?"
        params.append(float(args["min_qty"]))
    if args.get("search"):
        s = "%" + args["search"] + "%"
        query += " AND (l.title LIKE ? OR l.description LIKE ?)"
        params += [s, s]

    query += " ORDER BY l.created_at DESC LIMIT 50"
    rows = db.execute(query, params).fetchall()
    return jsonify([_listing_dict(r) for r in rows])


@app.get("/api/listings/<listing_id>")
def get_listing(listing_id):
    db = get_db()
    db.execute(
        "UPDATE listings SET views_count=views_count+1 WHERE id=?",
        (listing_id,),
    )
    db.commit()
    row = db.execute(
        "SELECT l.*, u.username AS farmer_name, u.verified "
        "FROM listings l JOIN users u ON l.farmer_id=u.id WHERE l.id=?",
        (listing_id,),
    ).fetchone()
    if not row:
        return jsonify({"error": "Listing not found"}), 404
    return jsonify(_listing_dict(row))


@app.post("/api/listings")
@require_auth
def create_listing():
    if g.user["role"] != "farmer":
        return jsonify({"error": "Only farmers can create listings"}), 403

    data = request.get_json(silent=True) or {}
    for field in ("title", "crop_type", "quantity_tons", "price_per_ton"):
        if not data.get(field):
            return jsonify({"error": "Missing field: %s" % field}), 400

    import uuid

    lid = "lst-%s" % uuid.uuid4().hex[:8]
    db = get_db()
    db.execute(
        "INSERT INTO listings "
        "(id,farmer_id,title,crop_type,quantity_tons,price_per_ton,"
        "currency,harvest_date,quality_grade,description,location,certifications) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            lid,
            g.user["id"],
            data["title"],
            data["crop_type"],
            data["quantity_tons"],
            data["price_per_ton"],
            data.get("currency", "USD"),
            data.get("harvest_date"),
            data.get("quality_grade", ""),
            data.get("description", ""),
            data.get("location", ""),
            json.dumps(data.get("certifications", [])),
        ),
    )
    db.commit()
    row = db.execute(
        "SELECT l.*, u.username AS farmer_name, u.verified "
        "FROM listings l JOIN users u ON l.farmer_id=u.id WHERE l.id=?",
        (lid,),
    ).fetchone()
    return jsonify(_listing_dict(row)), 201


@app.post("/api/orders")
@require_auth
def place_order():
    if g.user["role"] != "buyer":
        return jsonify({"error": "Only buyers can place orders"}), 403

    data = request.get_json(silent=True) or {}
    db = get_db()
    listing = db.execute(
        "SELECT * FROM listings WHERE id=? AND status='active'",
        (data.get("listing_id"),),
    ).fetchone()
    if not listing:
        return jsonify({"error": "Listing not found or no longer active"}), 404

    qty = float(data.get("quantity_tons", 0))
    price = float(listing["price_per_ton"])
    total = qty * price

    import uuid

    oid = "ord-%s" % uuid.uuid4().hex[:8]
    db.execute(
        "INSERT INTO orders "
        "(id,listing_id,buyer_id,quantity_tons,agreed_price,"
        "total_amount,notes,delivery_address) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (
            oid,
            data["listing_id"],
            g.user["id"],
            qty,
            price,
            total,
            data.get("notes", ""),
            data.get("delivery_address", ""),
        ),
    )
    db.commit()
    return (
        jsonify({"order_id": oid, "total_amount": total, "status": "pending"}),
        201,
    )


@app.get("/api/dashboard")
@require_auth
def dashboard():
    db = get_db()
    user = g.user

    if user["role"] == "farmer":
        listings = db.execute("SELECT * FROM listings WHERE farmer_id=?", (user["id"],)).fetchall()
        preds = db.execute(
            "SELECT * FROM predictions WHERE farmer_id=? " "ORDER BY created_at DESC LIMIT 5",
            (user["id"],),
        ).fetchall()
        scans = db.execute(
            "SELECT id,severity,total_affected_pct,scanned_at "
            "FROM disease_scans WHERE farmer_id=? "
            "ORDER BY scanned_at DESC LIMIT 5",
            (user["id"],),
        ).fetchall()
        return jsonify(
            {
                "role": "farmer",
                "listings": [_listing_dict(r) for r in listings],
                "predictions": [dict(r) for r in preds],
                "disease_scans": [dict(r) for r in scans],
            }
        )

    orders = db.execute(
        "SELECT o.*, l.title, l.crop_type FROM orders o "
        "JOIN listings l ON o.listing_id=l.id "
        "WHERE o.buyer_id=? ORDER BY o.placed_at DESC",
        (user["id"],),
    ).fetchall()
    return jsonify({"role": "buyer", "orders": [dict(r) for r in orders]})


# ---------------------------------------------------------------------------
# ML Yield Prediction
# ---------------------------------------------------------------------------

def geocode_location(location_str: str):
    """Resolve location string to latitude, longitude using Nominatim API."""
    try:
        url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode({
            "q": location_str,
            "format": "json",
            "limit": 1
        })
        # Set user agent to satisfy OpenStreetMap policy
        req = urllib.request.Request(url, headers={"User-Agent": "PlantGuard-Agriculture-Assistant/1.0"})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            if isinstance(data, list):
                if len(data) == 0:
                    return "not_found"
                lat = float(data[0]["lat"])
                lon = float(data[0]["lon"])
                return lat, lon
    except Exception as e:
        app.logger.warning("Geocoding failed for %s: %s", location_str, e)
        return "api_error"
    return "not_found"

def fetch_weather_data(lat: float, lon: float, planting_date_str: str):
    """Fetch 90-day seasonal weather parameters from Open-Meteo API."""
    try:
        planting_date = datetime.strptime(planting_date_str, "%Y-%m-%d")
        end_date = planting_date + timedelta(days=90)
        
        now = datetime.now()
        if end_date > now:
            # Shift back to same period in previous year
            planting_date = planting_date.replace(year=planting_date.year - 1)
            if planting_date + timedelta(days=90) > now:
                planting_date = planting_date.replace(year=now.year - 1)
            end_date = planting_date + timedelta(days=90)
            
        start_str = planting_date.strftime("%Y-%m-%d")
        end_str = end_date.strftime("%Y-%m-%d")
        
        url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode({
            "latitude": lat,
            "longitude": lon,
            "start_date": start_str,
            "end_date": end_str,
            "daily": "temperature_2m_mean,temperature_2m_min,temperature_2m_max,rain_sum,relative_humidity_2m_mean",
            "timezone": "auto"
        })
        
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=8) as response:
            data = json.loads(response.read().decode())
            daily = data.get("daily", {})
            
            temp_means = [t for t in daily.get("temperature_2m_mean", []) if t is not None]
            temp_mins = [t for t in daily.get("temperature_2m_min", []) if t is not None]
            temp_maxs = [t for t in daily.get("temperature_2m_max", []) if t is not None]
            rain_sums = [r for r in daily.get("rain_sum", []) if r is not None]
            humidity_means = [h for h in daily.get("relative_humidity_2m_mean", []) if h is not None]
            
            if temp_means and temp_mins and temp_maxs and humidity_means:
                return {
                    "temperature_avg": float(sum(temp_means) / len(temp_means)),
                    "temperature_min": float(sum(temp_mins) / len(temp_mins)),
                    "temperature_max": float(sum(temp_maxs) / len(temp_maxs)),
                    "rainfall_mm": float(sum(rain_sums)),
                    "humidity_percent": float(sum(humidity_means) / len(humidity_means))
                }
    except Exception as e:
        app.logger.warning("Weather fetch failed for lat=%s, lon=%s: %s", lat, lon, e)
    return None

predictor = YieldPredictor()


@app.post("/api/predict/yield")
@require_auth
def predict_yield():
    data = request.get_json(silent=True) or {}
    
    # Retrieve user location or request location
    location = data.get("location") or g.user.get("location") or "Punjab"
    
    state_mapping = {
        "andhra pradesh": "Andhra Pradesh",
        "arunachal pradesh": "Arunachal Pradesh",
        "assam": "Assam",
        "bihar": "Bihar",
        "chhattisgarh": "Chhattisgarh",
        "delhi": "Delhi",
        "goa": "Goa",
        "gujarat": "Gujarat",
        "haryana": "Haryana",
        "himachal pradesh": "Himachal Pradesh",
        "jammu and kashmir": "Jammu and Kashmir",
        "jharkhand": "Jharkhand",
        "karnataka": "Karnataka",
        "kerala": "Kerala",
        "madhya pradesh": "Madhya Pradesh",
        "maharashtra": "Maharashtra",
        "manipur": "Manipur",
        "meghalaya": "Meghalaya",
        "mizoram": "Mizoram",
        "nagaland": "Nagaland",
        "odisha": "Odisha",
        "puducherry": "Puducherry",
        "punjab": "Punjab",
        "sikkim": "Sikkim",
        "tamil nadu": "Tamil Nadu",
        "telangana": "Telangana",
        "tripura": "Tripura",
        "uttar pradesh": "Uttar Pradesh",
        "uttarakhand": "Uttarakhand",
        "west bengal": "West Bengal"
    }

    matched_state = None
    location_lower = location.lower().strip()
    for state_key, state_name in state_mapping.items():
        if state_key in location_lower:
            matched_state = state_name
            break

    if not matched_state:
        return jsonify({
            "error": f"Unsupported location: '{location}'. Please select a valid state from the supported list."
        }), 400

    location = matched_state
    planting_date = data.get("planting_date", "2025-01-01")
    
    # Sowing season / month validation based on crop type
    try:
        dt = datetime.strptime(planting_date, "%Y-%m-%d")
        month = dt.month
    except ValueError:
        return jsonify({"error": "Invalid planting date format. Please use YYYY-MM-DD format."}), 400

    crop_type = data.get("crop_type")
    if not crop_type:
        return jsonify({"error": "Missing required field: crop_type"}), 400
        
    crop_type_clean = crop_type.lower().strip()
    ALLOWED_CROPS = {"wheat", "rice", "corn", "potato", "sugarcane"}
    if crop_type_clean not in ALLOWED_CROPS:
        return jsonify({
            "error": f"Unsupported crop type: '{crop_type}'. Predictions are only supported for: {', '.join(sorted(list(ALLOWED_CROPS)))}."
        }), 400
    
    crop_sowing_windows = {
        "wheat": {
            "months": [10, 11, 12, 1],  # Oct to Jan
            "season": "Rabi (winter)",
            "standard_months": "October to January"
        },
        "potato": {
            "months": [10, 11, 12, 1],  # Oct to Jan
            "season": "Rabi (winter)",
            "standard_months": "October to January"
        },
        "sugarcane": {
            "months": [10, 11, 12, 1, 2, 3, 4],  # Oct to Apr
            "season": "perennial / long-duration",
            "standard_months": "October to April"
        },
        "rice": {
            "months": [6, 7, 8, 9, 11, 12],  # Jun-Sep (Kharif) and Nov-Dec (Winter)
            "season": "Kharif (monsoon) or Winter",
            "standard_months": "June to September, or November to December"
        },
        "corn": {
            "months": [5, 6, 7, 8, 10, 11],  # May-Aug (Kharif) and Oct-Nov (Rabi)
            "season": "Kharif (monsoon) or Rabi (winter)",
            "standard_months": "May to August, or October to November"
        }
    }

    if crop_type_clean in crop_sowing_windows:
        window = crop_sowing_windows[crop_type_clean]
        if month not in window["months"]:
            return jsonify({
                "error": f"Invalid planting date for {crop_type.capitalize()}: Sowing in {dt.strftime('%B')} is atypical. {crop_type.capitalize()} is a {window['season']} crop and is typically sown between {window['standard_months']}."
            }), 400

    # Automatic weather lookup
    weather = None
    coords = geocode_location(location)
    
    # Handle geocoding validation
    if coords == "not_found":
        return jsonify({"error": f"Invalid location: '{location}' could not be resolved. Please enter a valid state, city, or district name."}), 400
        
    if isinstance(coords, tuple):
        lat, lon = coords
        weather = fetch_weather_data(lat, lon, planting_date)
        
    if weather:
        print(f"  [API] Weather auto-fetched for {location}: {weather}")
        rainfall = weather["rainfall_mm"]
        temp_avg = weather["temperature_avg"]
        temp_min = weather["temperature_min"]
        temp_max = weather["temperature_max"]
        humidity = weather["humidity_percent"]
    else:
        # Fallback values if offline/failed but location is valid/lookup failed due to network
        print(f"  [API] Weather fetch failed for {location}; using default seasonal fallback")
        rainfall = 600.0
        temp_avg = 22.0
        temp_min = 15.0
        temp_max = 30.0
        humidity = 65.0

    # Determine irrigation type automatically based on crop-specific water requirements
    CROP_WATER_REQ = {
        "rice": (1200.0, "flood"),
        "wheat": (500.0, "sprinkler"),
        "corn": (600.0, "sprinkler"),
        "potato": (550.0, "drip"),
        "sugarcane": (1800.0, "drip")
    }
    req_water, irr_method = CROP_WATER_REQ.get(crop_type_clean, (500.0, "sprinkler"))
    if rainfall >= req_water:
        computed_irrigation_type = "none"
    else:
        computed_irrigation_type = irr_method

    # Map of states to lists of valid soil types
    STATE_SOIL_OPTIONS = {
        "Punjab": ["loam", "silt", "clay_loam", "sandy"],
        "Haryana": ["loam", "silt", "clay_loam", "sandy"],
        "Uttar Pradesh": ["loam", "silt", "clay_loam", "clay"],
        "Bihar": ["loam", "silt", "clay_loam", "clay"],
        "Delhi": ["loam", "silt", "sandy"],
        "West Bengal": ["clay_loam", "clay", "loam", "silt", "sandy"],
        "Assam": ["silt", "clay_loam", "loam", "clay"],
        "Odisha": ["clay_loam", "loam", "sandy", "clay"],
        "Maharashtra": ["clay", "clay_loam", "loam", "sandy"],
        "Gujarat": ["clay", "clay_loam", "sandy", "loam"],
        "Telangana": ["clay", "clay_loam", "loam", "sandy"],
        "Madhya Pradesh": ["clay_loam", "clay", "loam", "silt"],
        "Karnataka": ["clay_loam", "loam", "sandy", "clay", "peat"],
        "Andhra Pradesh": ["clay_loam", "clay", "loam", "sandy"],
        "Tamil Nadu": ["loam", "clay_loam", "sandy", "clay"],
        "Chhattisgarh": ["loam", "clay_loam", "clay"],
        "Jharkhand": ["loam", "sandy", "clay_loam"],
        "Manipur": ["loam", "silt", "clay_loam", "peat"],
        "Mizoram": ["loam", "silt", "clay_loam", "peat"],
        "Nagaland": ["loam", "silt", "clay_loam", "peat"],
        "Tripura": ["loam", "silt", "clay_loam"],
        "Puducherry": ["loam", "sandy", "clay_loam"],
        "Kerala": ["sandy", "loam", "silt", "peat"],
        "Goa": ["sandy", "loam", "clay_loam"],
        "Meghalaya": ["silt", "loam", "sandy", "peat"],
        "Jammu and Kashmir": ["peat", "silt", "loam", "clay_loam", "chalky"],
        "Himachal Pradesh": ["peat", "silt", "loam", "clay_loam", "chalky"],
        "Uttarakhand": ["peat", "silt", "loam", "clay_loam", "chalky"],
        "Sikkim": ["peat", "silt", "loam", "clay_loam"],
        "Arunachal Pradesh": ["peat", "silt", "loam", "clay_loam"]
    }

    # Extract soil type from request
    soil_type = data.get("soil_type", "loam").lower().strip()
    
    # Validate soil type is possible for the given state
    valid_soils = STATE_SOIL_OPTIONS.get(location, ["loam"])
    if soil_type not in valid_soils:
        return jsonify({
            "error": f"Invalid soil type '{soil_type}' for state '{location}'. Expected one of: {', '.join(valid_soils)}."
        }), 400

    try:
        cf = CropFeatures(
            crop_type=data["crop_type"],
            area_hectares=float(data["area_hectares"]),
            planting_date=planting_date,
            soil_type=soil_type,
            irrigation_type=computed_irrigation_type,
            rainfall_mm=rainfall,
            temperature_avg=temp_avg,
            temperature_min=temp_min,
            temperature_max=temp_max,
            humidity_percent=humidity,
            solar_radiation=float(data.get("solar_radiation", 18.0)),
            fertilizer_kg_per_ha=float(data.get("fertilizer_kg_per_ha", 0)),
            pesticide_applications=int(data.get("pesticide_applications", 0)),
            historical_yield_avg=data.get("historical_yield_avg"),
        )
    except KeyError as e:
        return jsonify({"error": "Missing required field: %s" % e}), 400

    try:
        result = predictor.predict(cf)
    except Exception as e:
        return jsonify({"error": "Prediction error: %s" % str(e)}), 500

    db = get_db()
    db.execute(
        "INSERT INTO predictions "
        "(farmer_id,crop_type,predicted_yield,confidence,lower_bound,"
        "upper_bound,recommendations,feature_importance,model_version) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (
            g.user["id"],
            data["crop_type"],
            result.predicted_yield_tons,
            result.confidence_score,
            result.lower_bound,
            result.upper_bound,
            json.dumps(result.recommendations),
            json.dumps(result.feature_importance),
            result.model_version,
        ),
    )
    db.commit()

    return jsonify(
        {
            "predicted_yield_tons": result.predicted_yield_tons,
            "confidence_score": result.confidence_score,
            "lower_bound": result.lower_bound,
            "upper_bound": result.upper_bound,
            "feature_importance": result.feature_importance,
            "recommendations": result.recommendations,
            "model_version": result.model_version,
            "weather": {
                "temperature_avg": round(temp_avg, 1),
                "temperature_min": round(temp_min, 1),
                "temperature_max": round(temp_max, 1),
                "rainfall_mm": round(rainfall, 1),
                "humidity_percent": round(humidity, 1)
            }
        }
    )


# ---------------------------------------------------------------------------
# Computer Vision Disease Scan
# ---------------------------------------------------------------------------


@app.post("/api/scan/disease")
@require_auth
def scan_disease():
    try:
        if request.files.get("image"):
            image_data = request.files["image"].read()
        elif request.is_json and request.json.get("image_b64"):
            import base64

            image_data = base64.b64decode(request.json["image_b64"])
        else:
            return (
                jsonify({"error": ("Provide image as multipart file or image_b64 in JSON")}),
                400,
            )

        result = scan_uploaded_image(image_data)

        db = get_db()
        db.execute(
            "INSERT INTO disease_scans "
            "(farmer_id,severity,total_affected_pct,diseases,"
            "recommendations,processing_ms,annotated_image) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                g.user["id"],
                result["overall_severity"],
                result["total_affected_percent"],
                json.dumps(result["diseases"]),
                json.dumps(result["recommendations"]),
                result["processing_time_ms"],
                result.get("annotated_image_b64", ""),
            ),
        )
        db.commit()
        return jsonify(result)

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _user_dict(row):
    d = dict(row)
    d.pop("password_hash", None)
    return d


def _listing_dict(row):
    d = dict(row)
    if isinstance(d.get("certifications"), str):
        try:
            d["certifications"] = json.loads(d["certifications"])
        except Exception:
            d["certifications"] = []
    return d


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("PlantGuard - Smart Agriculture API")
    print("------------------------------------")
    init_db()
    print("  Server starting on http://localhost:5000")
    print("  Demo login -> ramesh_farmer / demo123  (farmer)")
    print("             -> sarah_buyer   / demo123  (buyer)")
    print("------------------------------------")
    app.run(debug=True, port=5000)
    

@app.route('/')
def home():
    return "Welcome to Smart Agriculture Assistant 🌱"
