from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import random
import time
from datetime import datetime, timedelta

# ─── InfluxDB Cloud ───────────────────────────────────────────────────────────
from influxdb_client import InfluxDBClient

INFLUX_URL         = "https://us-east-1-1.aws.cloud2.influxdata.com"
INFLUX_TOKEN       = "1vSfbUrVl7YAGjxDZUVxAEYd57FEOgIbx0z6g4azKdOOI7dgMzkOFsuR3uAUrc1MzARBadD4-daW7LLJDwp0MQ=="
INFLUX_ORG         = "a58176e6b6ef11e9"
INFLUX_BUCKET      = "water_quality"
INFLUX_MEASUREMENT = "capteur_eau"

influx_client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
query_api     = influx_client.query_api()

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────
#  FIELD NAMES
# ─────────────────────────────────────────────
SENSOR_FIELDS = ["temperature", "ph", "turbidity", "conductivite", "oxygen", "SO2"]

# ─────────────────────────────────────────────
#  INFLUXDB READER  (with short-lived cache)
# ─────────────────────────────────────────────
_last_reading: dict | None = None
_last_fetch_ts: float = 0.0
CACHE_TTL = 2.5   # seconds


def _build_field_filter(fields: list) -> str:
    return " or ".join(f'r._field == "{f}"' for f in fields)


def fetch_latest_from_influx() -> dict | None:
    global _last_reading, _last_fetch_ts
    now = time.time()
    if _last_reading and (now - _last_fetch_ts) < CACHE_TTL:
        return _last_reading

    for time_range in ("1h", "6h", "24h", "30d"):
        reading = {}
        latest_time = None

        for field in SENSOR_FIELDS:
            flux_query = f"""
            from(bucket: "{INFLUX_BUCKET}")
              |> range(start: -{time_range})
              |> filter(fn: (r) => r._measurement == "{INFLUX_MEASUREMENT}")
              |> filter(fn: (r) => r._field == "{field}")
              |> sort(columns: ["_time"], desc: true)
              |> limit(n: 1)
            """
            try:
                tables = query_api.query(flux_query, org=INFLUX_ORG)
                for table in tables:
                    for record in table.records:
                        reading[field] = round(float(record.get_value()), 4)
                        t = record.get_time()
                        if latest_time is None or t > latest_time:
                            latest_time = t
            except Exception as e:
                print(f"⚠  InfluxDB read error ({field}, {time_range}): {e}")

        if all(f in reading for f in SENSOR_FIELDS) and latest_time:
            reading["timestamp"] = latest_time.isoformat()
            _last_reading = reading
            _last_fetch_ts = now
            return reading

    return _last_reading

# ─────────────────────────────────────────────
#  WATER QUALITY INDEX  (Reference-table based)
# ─────────────────────────────────────────────
#  Paramètre        Excellent   Bon            Acceptable      Limite          Mauvais
#  Température(°C)  < 15        15–20          20–25           25–30           > 30
#  pH               6.5–7.5     6.0-6.5/7.5-8  5.5-6.0/8-8.5  5.0-5.5/8.5-9  <5.0/>9.0
#  Turbidité (%)    0–10        10–30          30–60           60–80           > 80
#  Conductivité     < 300       300–600        600–900         900–1200        > 1200
#  SO₂ (mg/L)       < 50        50–150         150–200         200–250         > 250
#  Oxygène (mg/L)   > 8         6–8            4–6             2–4             < 2

QUALITY_SCORES = {"EXCELLENT": 100, "BON": 75, "ACCEPTABLE": 50, "LIMITE": 25, "MAUVAIS": 0}
QUALITY_COLORS = {
    "EXCELLENT": "#00e676",
    "BON":       "#69f0ae",
    "ACCEPTABLE":"#ffab00",
    "LIMITE":    "#ff6d00",
    "MAUVAIS":   "#ff1744",
}
PARAM_WEIGHTS = {
    "temperature": 0.15,
    "ph":          0.20,
    "turbidity":   0.15,
    "conductivite":0.15,
    "oxygen":      0.25,
    "SO2":         0.10,
}


def _classify_param(param: str, val: float) -> str:
    """Map a single sensor value to one of the 5 quality levels."""
    if param == "temperature":
        if val < 15:            return "EXCELLENT"
        elif val < 20:          return "BON"
        elif val < 25:          return "ACCEPTABLE"
        elif val <= 30:         return "LIMITE"
        else:                   return "MAUVAIS"
    elif param == "ph":
        if 6.5 <= val <= 7.5:                           return "EXCELLENT"
        elif (6.0 <= val < 6.5) or (7.5 < val <= 8.0): return "BON"
        elif (5.5 <= val < 6.0) or (8.0 < val <= 8.5): return "ACCEPTABLE"
        elif (5.0 <= val < 5.5) or (8.5 < val <= 9.0): return "LIMITE"
        else:                                            return "MAUVAIS"
    elif param == "turbidity":       # in %
        if val <= 10:           return "EXCELLENT"
        elif val <= 30:         return "BON"
        elif val <= 60:         return "ACCEPTABLE"
        elif val <= 80:         return "LIMITE"
        else:                   return "MAUVAIS"
    elif param == "conductivite":
        if val < 300:           return "EXCELLENT"
        elif val < 600:         return "BON"
        elif val < 900:         return "ACCEPTABLE"
        elif val <= 1200:       return "LIMITE"
        else:                   return "MAUVAIS"
    elif param == "SO2":             # mg/L
        if val < 50:            return "EXCELLENT"
        elif val < 150:         return "BON"
        elif val < 200:         return "ACCEPTABLE"
        elif val <= 250:        return "LIMITE"
        else:                   return "MAUVAIS"
    elif param == "oxygen":          # mg/L dissolved oxygen
        if val > 8:             return "EXCELLENT"
        elif val >= 6:          return "BON"
        elif val >= 4:          return "ACCEPTABLE"
        elif val >= 2:          return "LIMITE"
        else:                   return "MAUVAIS"
    return "MAUVAIS"


def _determine_pollution_nature(param_levels: dict) -> str:
    """Infer the nature of pollution from which parameters are degraded."""
    bad = {p for p, lv in param_levels.items() if lv in ("MAUVAIS", "LIMITE")}
    hints = []
    if "conductivite" in bad or "SO2" in bad:
        hints.append("Pollution chimique (minéraux/sulfates)")
    if "turbidity" in bad:
        hints.append("Pollution physique (turbidité élevée)")
    if "oxygen" in bad:
        hints.append("Pollution organique (déficit en O₂)")
    if "ph" in bad:
        hints.append("Déséquilibre acido-basique (pH hors norme)")
    if "temperature" in bad:
        hints.append("Pollution thermique (température élevée)")
    return " | ".join(hints) if hints else "Aucune pollution détectée"


def calculate_wqi(data: dict) -> dict:
    param_levels: dict = {}
    weighted_sum = total_weight = 0.0
    scores: dict = {}

    for param, weight in PARAM_WEIGHTS.items():
        val = data.get(param)
        if val is None:
            continue
        level = _classify_param(param, val)
        param_levels[param] = level
        score = float(QUALITY_SCORES[level])
        scores[param]  = score
        weighted_sum  += score * weight
        total_weight  += weight

    wqi = round(weighted_sum / total_weight if total_weight else 0, 1)

    if wqi >= 87.5:   quality_level = "EXCELLENT"
    elif wqi >= 62.5: quality_level = "BON"
    elif wqi >= 37.5: quality_level = "ACCEPTABLE"
    elif wqi >= 12.5: quality_level = "LIMITE"
    else:             quality_level = "MAUVAIS"

    # Legacy classification kept for frontend compatibility
    legacy = {
        "EXCELLENT":  ("CLEAN",    QUALITY_COLORS["EXCELLENT"]),
        "BON":        ("CLEAN",    QUALITY_COLORS["BON"]),
        "ACCEPTABLE": ("MODERATE", QUALITY_COLORS["ACCEPTABLE"]),
        "LIMITE":     ("POLLUTED", QUALITY_COLORS["LIMITE"]),
        "MAUVAIS":    ("POLLUTED", QUALITY_COLORS["MAUVAIS"]),
    }
    classification, color = legacy[quality_level]

    return {
        "wqi":              wqi,
        "classification":   classification,
        "quality_level":    quality_level,
        "color":            color,
        "sub_scores":       scores,
        "param_levels":     param_levels,
        "pollution_nature": _determine_pollution_nature(param_levels),
    }


# ─────────────────────────────────────────────
#  ML MODEL TRAINING
# ─────────────────────────────────────────────
FEATURES = ["temperature", "ph", "turbidity", "conductivite", "oxygen", "SO2"]


def generate_training_data(n: int = 2000) -> pd.DataFrame:
    rows = []
    for _ in range(n):
        pollution = random.random()
        temp  = random.gauss(22 + pollution * 8, 2)
        ph    = random.gauss(7.5 - pollution * 1.5, 0.4)
        turb  = max(0, random.gauss(1 + pollution * 15, 2))
        cond  = random.gauss(300 + pollution * 400, 50)
        oxy   = max(0, random.gauss(9 - pollution * 6, 0.8))
        SO2   = max(0, random.gauss(0.01 + pollution * 0.15, 0.02))
        wqi_data = {"ph": ph, "turbidity": turb, "oxygen": oxy,
                    "conductivite": cond, "temperature": temp, "SO2": SO2}
        wqi = calculate_wqi(wqi_data)["wqi"]
        rows.append({
            "temperature": temp, "ph": ph, "turbidity": turb,
            "conductivite": cond, "oxygen": oxy, "SO2": SO2,
            "pollution_pct": round(100 - wqi, 2)
        })
    return pd.DataFrame(rows)


print("⚙  Training ML models...")
df_train = generate_training_data(2000)
X = df_train[FEATURES]
y = df_train["pollution_pct"]

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

rf_model = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42)
rf_model.fit(X_scaled, y)

lr_model = LinearRegression()
lr_model.fit(X_scaled, y)
print("✅ Models trained successfully!")


# ─────────────────────────────────────────────
#  HISTORY BUFFER
# ─────────────────────────────────────────────
HISTORY:       list = []
ALERT_HISTORY: list = []
HISTORY_LIMIT       = 100
ALERT_HISTORY_LIMIT = 500


def add_to_history(reading: dict, wqi_info: dict):
    if HISTORY and HISTORY[-1].get("timestamp") == reading.get("timestamp"):
        return
    HISTORY.append({**reading, "wqi": wqi_info["wqi"],
                    "classification": wqi_info["classification"],
                    "color": wqi_info["color"]})
    if len(HISTORY) > HISTORY_LIMIT:
        HISTORY.pop(0)


# ─────────────────────────────────────────────
#  ALERT ENGINE
# ─────────────────────────────────────────────
THRESHOLDS = {
    "ph":          {"min": 6.5, "max": 8.5,  "unit": "",       "name": "pH"},
    "turbidity":   {"min": 0,   "max": 4.0,  "unit": " NTU",   "name": "Turbidité"},
    "oxygen":      {"min": 5.0, "max": 14.0, "unit": " mg/L",  "name": "Oxygène Dissous"},
    "temperature": {"min": 10,  "max": 30.0, "unit": "°C",     "name": "Température"},
    "conductivite": {"min": 50,  "max": 500,  "unit": " µS/cm", "name": "Conductivité"},
    "SO2":         {"min": 0,   "max": 0.1,  "unit": " mg/L",  "name": "SO₂"},
}


def generate_alerts(reading: dict, save_to_history: bool = False) -> list:
    alerts = []
    now = datetime.now()
    for param, rule in THRESHOLDS.items():
        val = reading.get(param)
        if val is None:
            continue
        if val < rule["min"]:
            severity = "CRITICAL" if val < rule["min"] * 0.8 else "WARNING"
            alerts.append({
                "id":        f"{param}_{int(time.time()*1000)}",
                "param":     rule["name"],
                "value":     f"{val}{rule['unit']}",
                "message":   f"{rule['name']} trop bas : {val}{rule['unit']} (min {rule['min']}{rule['unit']})",
                "severity":  severity,
                "timestamp": now.isoformat(),
                "resolved":  False
            })
        elif val > rule["max"]:
            severity = "CRITICAL" if val > rule["max"] * 1.2 else "WARNING"
            alerts.append({
                "id":        f"{param}_{int(time.time()*1000)}",
                "param":     rule["name"],
                "value":     f"{val}{rule['unit']}",
                "message":   f"{rule['name']} trop élevé : {val}{rule['unit']} (max {rule['max']}{rule['unit']})",
                "severity":  severity,
                "timestamp": now.isoformat(),
                "resolved":  False
            })

    if save_to_history:
        current_params = {a["param"] for a in alerts}
        for past in reversed(ALERT_HISTORY):
            if not past["resolved"] and past["param"] not in current_params:
                past["resolved"]    = True
                past["resolved_at"] = now.isoformat()
        for alert in alerts:
            ALERT_HISTORY.append(dict(alert))
        if len(ALERT_HISTORY) > ALERT_HISTORY_LIMIT:
            del ALERT_HISTORY[:len(ALERT_HISTORY) - ALERT_HISTORY_LIMIT]

    return alerts


# ─────────────────────────────────────────────
#  API ROUTES
# ─────────────────────────────────────────────

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/data")
def get_data():
    reading = fetch_latest_from_influx()
    if reading is None:
        return jsonify({"error": "Aucune donnée disponible dans InfluxDB"}), 503

    wqi_info = calculate_wqi(reading)
    add_to_history(reading, wqi_info)

    features_df     = pd.DataFrame([[reading[f] for f in FEATURES]], columns=FEATURES)
    features_scaled = scaler.transform(features_df)
    pollution_rf    = float(np.clip(rf_model.predict(features_scaled)[0], 0, 100))
    pollution_lr    = float(np.clip(lr_model.predict(features_scaled)[0], 0, 100))

    pollution = {
        "random_forest":     round(pollution_rf, 2),
        "linear_regression": round(pollution_lr, 2),
        "average":           round((pollution_rf + pollution_lr) / 2, 2)
    }

    return jsonify({
        "sensors":          reading,
        "wqi":              wqi_info,
        "pollution":        pollution,
        "pollution_nature": wqi_info["pollution_nature"],
        "quality_level":    wqi_info["quality_level"],
        "param_levels":     wqi_info["param_levels"],
        "alerts":           generate_alerts(reading, save_to_history=True)
    })


@app.route("/predict")
def get_prediction():
    if len(HISTORY) < 5:
        return jsonify({"error": "Not enough history yet", "predictions": []})

    last = HISTORY[-1]
    predictions = []
    prev = {f: last[f] for f in FEATURES}

    for i in range(1, 6):
        noise     = {f: random.gauss(0, 0.05 * abs(prev[f]) + 0.1) for f in FEATURES}
        next_vals = {f: prev[f] + noise[f] for f in FEATURES}
        next_vals["ph"]      = float(np.clip(next_vals["ph"],      4.0, 10.0))
        next_vals["oxygen"]  = float(np.clip(next_vals["oxygen"],  0.0, 14.0))
        next_vals["turbidity"] = max(0.0, next_vals["turbidity"])

        arr_scaled = scaler.transform([[next_vals[f] for f in FEATURES]])
        poll_rf    = float(np.clip(rf_model.predict(arr_scaled)[0], 0, 100))
        wqi_p      = calculate_wqi(next_vals)

        ts = datetime.now() + timedelta(seconds=i * 3)
        predictions.append({
            "step":             i,
            "timestamp":        ts.isoformat(),
            "values":           {k: round(v, 3) for k, v in next_vals.items()},
            "pollution_pct":    round(poll_rf, 2),
            "wqi":              wqi_p["wqi"],
            "classification":   wqi_p["classification"],
            "quality_level":    wqi_p["quality_level"],
            "color":            wqi_p["color"],
            "pollution_nature": wqi_p["pollution_nature"],
        })
        prev = next_vals

    importances = dict(zip(FEATURES, rf_model.feature_importances_.tolist()))
    return jsonify({
        "predictions":        predictions,
        "feature_importance": {k: round(v * 100, 1) for k, v in importances.items()},
        "model":              "Random Forest",
        "history_size":       len(HISTORY)
    })


@app.route("/alerts")
def get_alerts():
    if not HISTORY:
        return jsonify({"alerts": [], "count": 0})
    alerts = generate_alerts(HISTORY[-1])
    return jsonify({"alerts": alerts, "count": len(alerts),
                    "timestamp": datetime.now().isoformat()})


@app.route("/alerts/history")
def get_alert_history():
    limit           = int(request.args.get("limit", 100))
    offset          = int(request.args.get("offset", 0))
    severity_filter = request.args.get("severity")
    param_filter    = request.args.get("param")

    result = list(reversed(ALERT_HISTORY))
    if severity_filter:
        result = [a for a in result if a["severity"] == severity_filter]
    if param_filter:
        result = [a for a in result if a["param"] == param_filter]

    total = len(result)
    page  = result[offset: offset + limit]
    return jsonify({
        "history":  page,
        "total":    total,
        "limit":    limit,
        "offset":   offset,
        "has_more": (offset + limit) < total
    })


@app.route("/history")
def get_history():
    limit = int(request.args.get("limit", 50))
    return jsonify({"history": HISTORY[-limit:], "total": len(HISTORY)})


@app.route("/history/influx")
def get_influx_history():
    """
    Historique complet depuis InfluxDB.
    Params : range (1h/6h/24h/7d), field (ph/temperature/oxygen…)
    """
    range_val = request.args.get("range", "1h")
    field     = request.args.get("field")
    filter_clause = f'|> filter(fn: (r) => r._field == "{field}")' if field else ""

    flux_query = f"""
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: -{range_val})
      |> filter(fn: (r) => r._measurement == "{INFLUX_MEASUREMENT}")
      {filter_clause}
      |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> sort(columns: ["_time"])
    """
    try:
        tables = query_api.query(flux_query, org=INFLUX_ORG)
        rows   = []
        for table in tables:
            for record in table.records:
                row = {"timestamp": record.get_time().isoformat()}
                for key in SENSOR_FIELDS:
                    if record.values.get(key) is not None:
                        row[key] = round(float(record.values[key]), 4)
                rows.append(row)
        return jsonify({"data": rows, "count": len(rows), "range": range_val})
    except Exception as e:
        return jsonify({"error": str(e), "data": []}), 500


@app.route("/stats")
def get_stats():
    range_val = request.args.get("range", "24h")

    flux_query = f"""
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: -{range_val})
      |> filter(fn: (r) => r._measurement == "{INFLUX_MEASUREMENT}")
      |> filter(fn: (r) => {_build_field_filter(SENSOR_FIELDS)})
      |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> sort(columns: ["_time"])
    """
    try:
        tables = query_api.query(flux_query, org=INFLUX_ORG)
        rows = []
        for table in tables:
            for record in table.records:
                row = {}
                for field in SENSOR_FIELDS:
                    val = record.values.get(field)
                    if val is not None:
                        row[field] = float(val)
                if row:
                    rows.append(row)
        if not rows:
            return jsonify({})
        df = pd.DataFrame(rows)
        stats = {}
        for col in SENSOR_FIELDS:
            if col in df:
                stats[col] = {
                    "min":   round(float(df[col].min()),  3),
                    "max":   round(float(df[col].max()),  3),
                    "mean":  round(float(df[col].mean()), 3),
                    "std":   round(float(df[col].std()),  3),
                    "count": int(df[col].count())
                }
        return jsonify({"stats": stats, "range": range_val, "count": len(rows)})
    except Exception as e:
        if not HISTORY:
            return jsonify({})
        df = pd.DataFrame(HISTORY)
        stats = {}
        for col in SENSOR_FIELDS:
            if col in df:
                stats[col] = {
                    "min":   round(float(df[col].min()),  3),
                    "max":   round(float(df[col].max()),  3),
                    "mean":  round(float(df[col].mean()), 3),
                    "std":   round(float(df[col].std()),  3),
                    "count": int(df[col].count())
                }
        return jsonify({"stats": stats, "range": "mémoire", "count": len(HISTORY)})

@app.route("/debug")
def debug_influx():
    for time_range in ("10m", "1h", "6h", "24h", "30d"):
        flux_query = f"""
        from(bucket: "{INFLUX_BUCKET}")
          |> range(start: -{time_range})
          |> filter(fn: (r) => r._measurement == "{INFLUX_MEASUREMENT}")
          |> filter(fn: (r) => r._field == "ph")
          |> sort(columns: ["_time"], desc: true)
          |> limit(n: 3)
        """
        try:
            tables = query_api.query(flux_query, org=INFLUX_ORG)
            results = []
            for table in tables:
                for record in table.records:
                    results.append({
                        "time": record.get_time().isoformat(),
                        "value": record.get_value()
                    })
            if results:
                return jsonify({"range": time_range, "ph_records": results})
        except Exception as e:
            return jsonify({"error": str(e), "range": time_range})
    return jsonify({"error": "No data found in any range"})
if __name__ == "__main__":
    app.run(debug=False, port=5050, host="0.0.0.0")
