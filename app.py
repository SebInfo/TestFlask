from flask import Flask, render_template, request, jsonify
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import folium

app = Flask(__name__)

# -----------------------------
# Utilitaires de lecture / nettoyage
# -----------------------------
def load_synop_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", low_memory=False)

    if "validity_time" not in df.columns:
        raise ValueError("Colonne 'validity_time' absente du CSV.")

    # Parse date ; ton fichier a l'air en ISO avec timezone +00:00
    df["validity_time"] = pd.to_datetime(df["validity_time"], errors="coerce", utc=True)
    df = df.dropna(subset=["validity_time"]).copy()

    # Détection Kelvin -> Celsius (t ~ 280K typiquement)
    # On convertit si la valeur médiane dépasse 100 (ça évite de casser si déjà en °C)
    for col in ["t", "td"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].median(skipna=True) and df[col].median(skipna=True) > 100:
                df[col] = df[col] - 273.15  # Kelvin -> °C

    # Vent / pression
    for col in ["ff", "dd", "pmer"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Option : ww si présent
    if "ww" in df.columns:
        df["ww"] = pd.to_numeric(df["ww"], errors="coerce")

    return df


def find_lat_lon_columns(df: pd.DataFrame):
    """Essaie de repérer des colonnes latitude/longitude usuelles."""
    candidates_lat = ["lat", "latitude", "LAT", "Latitude"]
    candidates_lon = ["lon", "longitude", "LON", "Longitude", "long"]
    lat_col = next((c for c in candidates_lat if c in df.columns), None)
    lon_col = next((c for c in candidates_lon if c in df.columns), None)
    return lat_col, lon_col


# -----------------------------
# Matplotlib -> base64 (affichage web)
# -----------------------------
def fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def plot_timeseries(df: pd.DataFrame, col: str, title: str) -> str:
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(df["validity_time"], df[col])
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(col)
    return fig_to_base64(fig)


def plot_daily_mean_temp(df: pd.DataFrame) -> str:
    # moyenne journalière de t (°C)
    tmp = df.dropna(subset=["t"]).copy()
    tmp["day"] = tmp["validity_time"].dt.floor("D")
    daily = tmp.groupby("day")["t"].mean()

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(daily.index, daily.values)
    ax.set_title("Température moyenne journalière (°C)")
    ax.set_xlabel("Jour")
    ax.set_ylabel("°C")
    return fig_to_base64(fig)


# -----------------------------
# Folium : carte interactive
# -----------------------------
def build_map(df: pd.DataFrame, center_lat: float, center_lon: float) -> str:
    m = folium.Map(location=[center_lat, center_lon], zoom_start=8, tiles="OpenStreetMap")

    lat_col, lon_col = find_lat_lon_columns(df)

    # Si on a des coordonnées dans le CSV, on pose quelques points (ex: dernières 200 obs)
    if lat_col and lon_col:
        sub = df.dropna(subset=[lat_col, lon_col]).copy()
        if not sub.empty:
            # pour éviter un rendu trop lourd
            sub = sub.sort_values("validity_time").tail(200)

            for _, r in sub.iterrows():
                popup = []
                popup.append(f"Date: {r['validity_time']}")
                if "t" in r and pd.notna(r["t"]):
                    popup.append(f"T: {r['t']:.1f} °C")
                if "ff" in r and pd.notna(r["ff"]):
                    popup.append(f"Vent: {r['ff']:.1f} m/s")
                if "pmer" in r and pd.notna(r["pmer"]):
                    popup.append(f"Pression: {r['pmer']:.0f} Pa")

                folium.CircleMarker(
                    location=[float(r[lat_col]), float(r[lon_col])],
                    radius=4,
                    popup="<br>".join(popup),
                    fill=True
                ).add_to(m)

            # recentrer automatiquement
            m.location = [float(sub[lat_col].median()), float(sub[lon_col].median())]

    else:
        # Sinon, on met juste un marqueur "station"
        folium.Marker(
            location=[center_lat, center_lon],
            popup="Station (coordonnées fournies / par défaut)"
        ).add_to(m)

    # Renvoie le HTML complet de la carte
    return m._repr_html_()


# -----------------------------
# Routes Flask
# -----------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/dashboard", methods=["GET"])
def dashboard():
    csv_path = request.args.get("csv", "data/meteoMontpellier.csv")

    # Option : période
    start = request.args.get("start")  # YYYY-MM-DD
    end = request.args.get("end")      # YYYY-MM-DD

    df = load_synop_csv(csv_path)

    if start:
        df = df[df["validity_time"] >= pd.to_datetime(start, utc=True)]
    if end:
        df = df[df["validity_time"] <= pd.to_datetime(end, utc=True)]

    # Quelques KPIs
    kpi = {}
    if "t" in df.columns:
        kpi["t_min"] = float(df["t"].min(skipna=True)) if df["t"].notna().any() else None
        kpi["t_max"] = float(df["t"].max(skipna=True)) if df["t"].notna().any() else None
        kpi["t_mean"] = float(df["t"].mean(skipna=True)) if df["t"].notna().any() else None

    if "ff" in df.columns:
        kpi["ff_mean"] = float(df["ff"].mean(skipna=True)) if df["ff"].notna().any() else None

    # Graphiques
    charts = {}
    if "t" in df.columns and df["t"].notna().any():
        charts["t_series"] = plot_timeseries(df.dropna(subset=["t"]), "t", "Température (°C) - série temporelle")
        charts["t_daily"] = plot_daily_mean_temp(df)

    if "pmer" in df.columns and df["pmer"].notna().any():
        charts["pmer_series"] = plot_timeseries(df.dropna(subset=["pmer"]), "pmer", "Pression au niveau mer (Pa)")

    # Petit tableau (dernières lignes)
    preview = df.sort_values("validity_time").tail(10)
    preview_rows = preview[["validity_time"] + [c for c in ["t", "td", "dd", "ff", "pmer", "ww"] if c in preview.columns]] \
        .to_dict(orient="records")

    return render_template(
        "dashboard.html",
        csv_path=csv_path,
        start=start,
        end=end,
        kpi=kpi,
        charts=charts,
        preview_rows=preview_rows
    )


@app.route("/map", methods=["GET"])
def map_view():
    csv_path = request.args.get("csv", "data/meteoMontpellier.csv")

    # Coordonnées par défaut si pas dans le CSV (Montpellier)
    center_lat = request.args.get("lat", default=43.6108, type=float)
    center_lon = request.args.get("lon", default=3.8767, type=float)

    df = load_synop_csv(csv_path)
    map_html = build_map(df, center_lat=center_lat, center_lon=center_lon)

    return render_template("map.html", csv_path=csv_path, map_html=map_html)


# API REST (optionnel mais très utile pédagogiquement)
@app.route("/api/stats", methods=["GET"])
def api_stats():
    csv_path = request.args.get("csv", "data/meteoMontpellier.csv")
    df = load_synop_csv(csv_path)

    out = {"rows": int(len(df))}
    if "t" in df.columns and df["t"].notna().any():
        out["t_min"] = float(df["t"].min(skipna=True))
        out["t_max"] = float(df["t"].max(skipna=True))
        out["t_mean"] = float(df["t"].mean(skipna=True))

    return jsonify(out)


if __name__ == "__main__":
    app.run(debug=True)
