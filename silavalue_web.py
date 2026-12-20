import os
import io
import sys
import json
import time
import base64
import datetime
import subprocess
import webbrowser
import urllib.request
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from streamlit import runtime

if __name__ == "__main__" and not runtime.exists():
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__),
           "--server.headless", "true", "--server.port", "8501",
           "--server.enableStaticServing", "true",
           "--browser.gatherUsageStats", "false",
           "--theme.base", "light", "--theme.primaryColor", "#C98A2B",
           "--theme.backgroundColor", "#F7F5F0", "--theme.secondaryBackgroundColor", "#FFFFFF",
           "--theme.textColor", "#14213D"]
    app = subprocess.Popen(cmd, cwd=here)
    time.sleep(4)
    webbrowser.open("http://localhost:8501")
    app.wait()
    sys.exit()

st.set_page_config(page_title="SilaValue | Private Residences", page_icon="◆", layout="wide",
                   initial_sidebar_state="collapsed")

folder = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(folder, "nakhon_sila_housing.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(folder, "..", "week1", "nakhon_sila_housing.csv")
static_dir = os.path.join(folder, "static")
CDN = "https://d8j0ntlcm91z4.cloudfront.net/user_3NclcE1L9TqzPv0Fe4Dmw5Onmct/"
HERO = "hf_20261218_011335_1b0b06cf-6637-4ea2-a129-b6b7e5870202.1353d7ecb22a54a9fa7ab23952237634ca4c8fb9522e2f130e46ab74baa9b0b6.png"
today = datetime.date.today().isoformat()

fill_cols = ["floor_area_sqm", "building_age_years", "distance_station_km", "school_quality_score", "flood_risk_score"]
base_num = ["floor_area_sqm", "land_area_sqm", "bedrooms", "bathrooms", "building_age_years",
            "recently_renovated", "floor_level", "parking_spaces", "distance_cbd_km",
            "distance_station_km", "distance_park_km", "school_quality_score",
            "flood_risk_score", "road_noise_db"]
new_feats = ["log_floor_area", "condo_x_area", "near_station", "condo_x_station", "age_after_20",
             "reno_x_age", "family_x_school", "high_flood_risk", "excess_noise", "years_since_2022",
             "after_2024_transit"]
num_cols = base_num + new_feats
cat_cols = ["property_type", "district", "quality_grade"]
types = ["Condominium", "Townhouse", "Detached house"]
districts = ["Central Business", "East Transit", "North Residential", "Riverside", "South Fringe", "University Quarter"]
bands = ["Under ฿3M", "฿3–5M", "฿5–8M", "฿8M+"]

groups = {
    "Size & land": ["floor_area_sqm", "land_area_sqm", "log_floor_area", "condo_x_area"],
    "Rooms & parking": ["bedrooms", "bathrooms", "parking_spaces", "floor_level"],
    "Location & transit": ["distance_cbd_km", "distance_station_km", "distance_park_km", "near_station",
                           "condo_x_station", "after_2024_transit", "district"],
    "Quality & age": ["building_age_years", "age_after_20", "recently_renovated", "reno_x_age", "quality_grade"],
    "Schools": ["school_quality_score", "family_x_school"],
    "Flood & noise": ["flood_risk_score", "high_flood_risk", "road_noise_db", "excess_noise"],
    "Market timing": ["years_since_2022"],
}


def mark_invalid(d):
    d["floor_area_sqm"] = d["floor_area_sqm"].where((d["floor_area_sqm"] > 0) & (d["floor_area_sqm"] <= 2000))
    d["building_age_years"] = d["building_age_years"].where(d["building_age_years"] >= 0)
    d["distance_station_km"] = d["distance_station_km"].where(d["distance_station_km"] >= 0)
    d["school_quality_score"] = d["school_quality_score"].where(d["school_quality_score"].between(1, 10))
    d["flood_risk_score"] = d["flood_risk_score"].where(d["flood_risk_score"].between(0, 100))
    return d


def clean_data(data, medians):
    d = mark_invalid(data.copy())
    for col in fill_cols:
        d[col] = d[col].fillna(d["property_type"].map(medians[col]))
    d["land_area_sqm"] = d["land_area_sqm"].fillna(0)
    d["floor_level"] = d["floor_level"].fillna(0)
    return d


def add_features(data):
    d = data.copy()
    is_condo = d["property_type"].eq("Condominium").astype(int)
    is_family_house = d["property_type"].isin(["Townhouse", "Detached house"]).astype(int)
    age = d["building_age_years"]
    log_area = np.log(d["floor_area_sqm"])
    near_station = np.exp(-d["distance_station_km"])
    valuation_date = pd.to_datetime(d["valuation_date"])
    d["log_floor_area"] = log_area
    d["condo_x_area"] = is_condo * log_area
    d["near_station"] = near_station
    d["condo_x_station"] = is_condo * near_station
    d["age_after_20"] = np.maximum(age - 20, 0)
    d["reno_x_age"] = d["recently_renovated"] * np.minimum(age, 20)
    d["family_x_school"] = is_family_house * d["school_quality_score"]
    d["high_flood_risk"] = (d["flood_risk_score"] > 75).astype(int)
    d["excess_noise"] = np.maximum(d["road_noise_db"] - 60, 0)
    d["years_since_2022"] = (valuation_date - pd.Timestamp("2022-01-01")).dt.days / 365.25
    d["after_2024_transit"] = ((valuation_date >= pd.Timestamp("2024-01-01")) & d["district"].isin(["East Transit", "University Quarter"])).astype(int)
    return d


def make_X(data, categories):
    d = data[num_cols + cat_cols].copy()
    for col in cat_cols:
        d[col] = pd.Categorical(d[col], categories=categories[col])
    return pd.get_dummies(d, columns=cat_cols, drop_first=True, dtype=int)


def price_band(v):
    if v < 3e6:
        return bands[0]
    if v < 5e6:
        return bands[1]
    if v < 8e6:
        return bands[2]
    return bands[3]


def comp_value(row, pool, k=10):
    same = pool[(pool["property_type"] == row["property_type"]) & (pool["district"] == row["district"])]
    if len(same) < k:
        same = pool[pool["property_type"] == row["property_type"]]
    gap = np.abs(np.log(same["floor_area_sqm"]) - np.log(row["floor_area_sqm"]))
    near = same.loc[gap.nsmallest(k).index]
    return float(np.median(near["sale_price_thb"] / near["floor_area_sqm"]) * row["floor_area_sqm"])



@st.cache_resource(show_spinner="Preparing the valuation engine...")
def load_engine():
    raw = pd.read_csv(data_path)
    categories = {col: sorted(raw[col].unique()) for col in cat_cols}
    df = mark_invalid(raw.copy())
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    medians = train_df.groupby("property_type")[fill_cols].median()
    train_df = add_features(clean_data(train_df, medians))
    val_df = add_features(clean_data(val_df, medians))
    X_train = make_X(train_df, categories)
    X_val = make_X(val_df, categories)
    model = LinearRegression()
    model.fit(X_train, np.log(train_df["sale_price_thb"]))

    y_val = val_df["sale_price_thb"].values
    pred_lr = np.exp(model.predict(X_val))
    pred_cmp = np.array([comp_value(r, train_df) for _, r in val_df.iterrows()])

    check = pd.DataFrame({"type": val_df["property_type"].values, "actual": y_val, "lr": pred_lr, "cmp": pred_cmp})
    check["resid"] = np.log(check["actual"]) - np.log(check["lr"])
    check["band"] = check["actual"].apply(price_band)
    check["lr_pct"] = np.abs(check["lr"] - check["actual"]) / check["actual"]
    check["cmp_pct"] = np.abs(check["cmp"] - check["actual"]) / check["actual"]

    quant = {}
    rel = {}
    for t in types:
        part = check[check["type"] == t]
        q = part["resid"].quantile([0.025, 0.1, 0.25, 0.75, 0.9, 0.975])
        quant[t] = [float(v) for v in q.values]
        band_rows = {}
        for b in bands:
            pb = part[part["band"] == b]
            if len(pb) >= 8:
                band_rows[b] = [float(pb["lr_pct"].median()), float(pb["cmp_pct"].median()), int(len(pb))]
        rel[t] = {"med": float(part["lr_pct"].median()), "cmp_med": float(part["cmp_pct"].median()),
                  "w10": float((part["lr_pct"] <= 0.10).mean()), "n": int(len(part)), "bands": band_rows}

    summary = {
        "lr_mae": float(mean_absolute_error(y_val, pred_lr)),
        "cmp_mae": float(mean_absolute_error(y_val, pred_cmp)),
        "lr_r2": float(r2_score(y_val, pred_lr)),
        "lr_med": float(check["lr_pct"].median()),
        "cmp_med": float(check["cmp_pct"].median()),
        "lr_w10": float((check["lr_pct"] <= 0.10).mean()),
        "cmp_w10": float((check["cmp_pct"] <= 0.10).mean()),
        "n_val": int(len(check)),
        "n_all": int(len(raw)),
    }

    cols = list(X_train.columns)
    col_group = []
    for c in cols:
        name = c
        for cat in ["district", "quality_grade"]:
            if c.startswith(cat + "_"):
                name = cat
        g = ""
        for gname, members in groups.items():
            if name in members:
                g = gname
        col_group.append(g)
    ref = X_train.groupby(train_df["property_type"].values).mean()

    train_df = train_df.assign(is_train=1)
    val_df = val_df.assign(is_train=0)
    market = pd.concat([train_df, val_df])
    rows = []
    for _, r in market.iterrows():
        rows.append([r["transaction_id"], str(r["valuation_date"])[:7], types.index(r["property_type"]),
                     districts.index(r["district"]), round(float(r["floor_area_sqm"]), 1), int(r["bedrooms"]),
                     int(r["bathrooms"]), round(float(r["building_age_years"]), 1), r["quality_grade"],
                     int(r["sale_price_thb"]), int(r["is_train"])])

    engine = {
        "cols": cols, "coef": [float(v) for v in model.coef_], "intercept": float(model.intercept_),
        "groups": list(groups.keys()), "colGroup": col_group,
        "ref": {t: [float(v) for v in ref.loc[t].values] for t in types},
        "quant": quant, "rel": rel, "summary": summary, "bands": bands,
        "types": types, "districts": districts, "market": rows,
    }
    return engine, model, categories, medians


engine, model, categories, medians = load_engine()


def py_estimate(row):
    d = add_features(clean_data(pd.DataFrame([row]), medians))
    return float(np.exp(model.predict(make_X(d, categories))[0]))


listings = {
    "sky": {
        "name": "Sila Sky Residence",
        "tag": "Condominium",
        "line": "An 18th-floor one-bedroom above the Sky-Train",
        "story": "A corner one-bedroom wrapped in floor-to-ceiling glass, finished in walnut, Calacatta marble and champagne bronze. Three hundred metres from the Central station, with the skyline and the evening train framed from the sofa.",
        "asking": 7_400_000,
        "pin": {"x": 19, "y": 38},
        "row": dict(valuation_date=today, property_type="Condominium", district="Central Business",
                    floor_area_sqm=61.4, land_area_sqm=0.0, bedrooms=1, bathrooms=1, building_age_years=8.9,
                    quality_grade="A", recently_renovated=0, floor_level=18, parking_spaces=1,
                    distance_cbd_km=1.81, distance_station_km=0.32, distance_park_km=1.12,
                    school_quality_score=6.7, flood_risk_score=24.5, road_noise_db=67.0),
        "img": {
            "day": "hf_20261218_010659_b70a6c72-e9c3-4a3b-8ee8-9c925e380507.97204c1309c4e63d073b40447565a419ada485a84384e055aec1ce65d6f30970.png",
            "night": "hf_20261218_005533_03510c69-3cd0-41ea-8fb3-e01823fcf87f.7fc5d3fceba5c14518e9f9589f444a98d33d0b41fb7afddb88d5e3e9aa10a0ac.png",
            "plan": "hf_20261218_010018_0582464f-1eb6-480a-a90f-ca6138d3599e.6612dbbf922c46443a42f296fac561a74bc5d1870781e8518b199466fa91a942.png",
        },
        "rooms": [
            {"name": "Living room", "note": "Skyline and Sky-Train view at blue hour", "x": 37, "y": 62,
             "img": "hf_20261218_010242_816ca2a8-908a-4ed4-bbda-4a5f349ce59c.d73fe44ca84fec67a480f63e3fe11b652e638c71b979d66cc5b67525fee4871c.png"},
            {"name": "Kitchen & dining", "note": "Calacatta island, walnut joinery", "x": 53, "y": 36,
             "img": "hf_20261218_011140_fc2d0199-2648-4600-8448-babdd7170586.d5c5e84fa93ef18043116aea806a5213c19bc411020d404e2a36b2af6a2d18ae.png"},
            {"name": "Master bedroom", "note": "King suite with walk-in wardrobe", "x": 69, "y": 61,
             "img": "hf_20261218_010314_9f50a112-e740-4f69-a421-94aea3f47b02.b76327d46222d26a0b52343f7c98ed761d1c374fd68263a224ba592a0a2fdb78.png"},
        ],
    },
    "uni": {
        "name": "University Townhome",
        "tag": "Townhouse",
        "line": "A travertine townhome on a leafy campus street",
        "story": "Travertine and teak on a quiet, tree-lined street in the University Quarter. An open ground floor runs from the front garden to a private rear courtyard, with three bedrooms upstairs and a top-rated school nearby.",
        "asking": 5_650_000,
        "pin": {"x": 42, "y": 72},
        "row": dict(valuation_date=today, property_type="Townhouse", district="University Quarter",
                    floor_area_sqm=149.3, land_area_sqm=108.2, bedrooms=3, bathrooms=3, building_age_years=6.5,
                    quality_grade="A", recently_renovated=0, floor_level=0, parking_spaces=1,
                    distance_cbd_km=4.31, distance_station_km=1.2, distance_park_km=0.9,
                    school_quality_score=8.1, flood_risk_score=18.0, road_noise_db=55.0),
        "img": {
            "day": "hf_20261218_010722_20afd3a9-58dc-40fe-9671-c5a3e05ea08f.46d0d6244d82a7c977124d820ee04c174a55c9f9a54284061d947a38d042e855.png",
            "night": "hf_20261218_005608_17a7333e-946b-467c-8808-46ab192d9fef.81d2344848eef9091e0e0e21f06705817b60f0e6b2fe65f407f7d883b3d48706.png",
            "plan": "hf_20261218_010100_a05adc80-bf6b-4def-a9d1-c19b76bceddb.b78cde9d40d5cabe5f25dabbe5487e5854689683d7070a5eea3b3b93b84baa1c.png",
        },
        "rooms": [
            {"name": "Living room", "note": "Travertine wall and floating teak stair", "x": 44, "y": 62,
             "img": "hf_20261218_010348_7471f269-b260-4643-a382-0bfebfb1c9bc.2ac4fce01affb5e7039b7b311e49499e48177d9b415a08f4f5e7289c2a40edf4.png"},
            {"name": "Kitchen & dining", "note": "Opens onto the rear courtyard garden", "x": 69, "y": 58,
             "img": "hf_20261218_011219_8a467583-2288-44f7-9e88-875430dd2c26.58bed4d73ca1a125ea3832259e8bad750c09d77d38e37503b92735eb7d506dc5.png"},
            {"name": "Master bedroom", "note": "Upstairs, overlooking the street trees", "x": 58, "y": 38,
             "img": "hf_20261218_010439_08454849-f616-4088-91e5-0c07e7b3f0d4.4166bba1aa4f2113e8320182ee40b072e970166d6a9ed1181155bf4442dddf63.png"},
        ],
    },
    "villa": {
        "name": "Riverside Villa",
        "tag": "Detached house",
        "line": "A four-bedroom pool villa on the river",
        "story": "Cantilevered walnut roofs over white limestone, a double-height living room under a glass chandelier, and an infinity pool that runs to the river. Six hundred square metres of tropical garden in the Riverside district.",
        "asking": 16_200_000,
        "pin": {"x": 82, "y": 78},
        "row": dict(valuation_date=today, property_type="Detached house", district="Riverside",
                    floor_area_sqm=320.0, land_area_sqm=640.0, bedrooms=4, bathrooms=5, building_age_years=4.0,
                    quality_grade="A", recently_renovated=0, floor_level=0, parking_spaces=2,
                    distance_cbd_km=6.2, distance_station_km=3.8, distance_park_km=0.7,
                    school_quality_score=7.9, flood_risk_score=48.0, road_noise_db=48.0),
        "img": {
            "day": "hf_20261218_010746_02b6883e-1c3a-493c-b795-f43c08af75ff.24c5c4b0441521ddb04570d86eb26dc940fe8620c24614eb785283a6370ba3b0.png",
            "night": "hf_20261218_005454_947687d9-edfc-4a05-9123-abd9fad4d1e6.f6b2a8543c79d54822fafc8d041885cd1938dae0dd307840fd69d04038abc66d.png",
            "plan": "hf_20261218_010139_d39e793a-1497-418e-a004-b0b1322eeff8.6331e678879ccec4268af5a4071a6499e0ff85acede0b330ab4bfe1546e26839.png",
        },
        "rooms": [
            {"name": "Living room", "note": "Double height, opening onto the pool", "x": 72, "y": 44,
             "img": "hf_20261218_010513_3319414c-0e14-4963-99ff-17401a139e98.ae92722d912d1c19978be2da54ba593acc1f997df396a7bc8aff397f8253ad63.png"},
            {"name": "Kitchen & dining", "note": "Marble island and a table for eight", "x": 45, "y": 50,
             "img": "hf_20261218_011245_e8c03a14-db26-4d67-bcaa-07f99bec81c3.02277420e8a4b65838dd98ac8fa4884987c27f41f89062f49be1e58323911d5c.png"},
            {"name": "Master suite", "note": "Upper floor, pool and river views", "x": 26, "y": 55,
             "img": "hf_20261218_010556_60fef1b6-6730-4010-a853-aa075776b98a.8062a4712a608d889be78ff361fccf14f5e87d9e1f3bf1aab6e0a96c6a4c0ac2.png"},
        ],
    },
}


def image_list():
    out = {"hero": HERO}
    for lid, L in listings.items():
        out[lid + "_day"] = L["img"]["day"]
        out[lid + "_night"] = L["img"]["night"]
        out[lid + "_plan"] = L["img"]["plan"]
        for i, r in enumerate(L["rooms"]):
            out[f"{lid}_room{i}"] = r["img"]
    return out


@st.cache_resource(show_spinner="Preparing high-resolution photos (first run only)...")
def prepare_images():
    os.makedirs(static_dir, exist_ok=True)
    done = {}
    for key, name in image_list().items():
        path = os.path.join(static_dir, key + ".jpg")
        if not os.path.exists(path):
            try:
                raw = urllib.request.urlopen(CDN + name, timeout=25).read()
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                w = 2600 if key == "hero" else 1920
                im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
                im = im.filter(ImageFilter.UnsharpMask(radius=1.4, percent=65, threshold=2))
                im.save(path, quality=90)
            except Exception:
                pass
        done[key] = os.path.exists(path)
    sky = "#41507A"
    hero_path = os.path.join(static_dir, "hero.jpg")
    if os.path.exists(hero_path):
        top = np.array(Image.open(hero_path).convert("RGB").resize((60, 40)))[:3].reshape(-1, 3).mean(axis=0)
        sky = "#%02x%02x%02x" % tuple(int(v) for v in top)
    return done, sky


def image_urls(mode):
    done, sky = prepare_images()
    urls = {}
    for key, name in image_list().items():
        if done[key] and mode == "static":
            urls[key] = "/app/static/" + key + ".jpg"
        elif done[key] and mode == "file":
            urls[key] = "static/" + key + ".jpg"
        elif done[key]:
            with open(os.path.join(static_dir, key + ".jpg"), "rb") as f:
                urls[key] = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
        else:
            urls[key] = CDN + name
    return urls, sky


def build_page(mode):
    urls, sky = image_urls(mode)
    homes = []
    for lid, L in listings.items():
        homes.append({
            "id": lid, "name": L["name"], "tag": L["tag"], "line": L["line"], "story": L["story"],
            "asking": L["asking"], "row": L["row"], "pin": L["pin"],
            "day": urls[lid + "_day"], "night": urls[lid + "_night"], "plan": urls[lid + "_plan"],
            "rooms": [{"name": r["name"], "note": r["note"], "x": r["x"], "y": r["y"], "img": urls[f"{lid}_room{i}"]}
                      for i, r in enumerate(L["rooms"])],
        })
    data = dict(engine)
    data.update({"homes": homes, "hero": urls["hero"], "sky": sky, "today": today})
    return PAGE.replace("__DATA__", json.dumps(data))


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SilaValue | Private Residences</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{--gold:#C98A2B;--gold2:#B06F12;--navy:#14213D;--muted:#6B7280;--line:rgba(20,33,61,.10);--green:#16A34A;--amber:#F59E0B;--red:#E11D48;--glass:rgba(255,255,255,.90)}
html,body{width:100%;height:100%;overflow:hidden;background:#0E1626;font-family:'Manrope',sans-serif;color:var(--navy);-webkit-font-smoothing:antialiased}
button{font-family:'Manrope',sans-serif;cursor:pointer}
.serif{font-family:'DM Serif Display',serif;font-weight:400}
.eyebrow{font-size:10.5px;font-weight:800;letter-spacing:2.4px;text-transform:uppercase;color:var(--gold2)}
.num{font-variant-numeric:tabular-nums;font-weight:800;letter-spacing:-.5px}

#viewport{position:fixed;inset:0;overflow:hidden;cursor:grab;touch-action:none}
#viewport.drag{cursor:grabbing}
#cam{position:absolute;inset:0;transform-origin:0 0;will-change:transform}
.scene{position:absolute;inset:0;opacity:0;visibility:hidden;transition:opacity .9s ease,visibility 0s linear .9s}
.scene.on{opacity:1;visibility:visible;transition:opacity .9s ease,visibility 0s}
.inner{position:absolute;inset:0;will-change:transform}
.frame{position:absolute;left:50%;top:50%;transform:translate(-50%,-50%)}
.frame.cover{width:max(100vw,calc(100vh*16/9));aspect-ratio:16/9}
.frame.plan{left:calc((100vw - 430px)/2 + 10px);top:calc(50% + 20px);width:min(calc(100vw - 500px),calc((100vh - 170px)*16/9));aspect-ratio:16/9;border-radius:18px;overflow:hidden;box-shadow:0 30px 80px rgba(0,0,0,.45)}
.frame.city{left:0;top:auto;bottom:0;transform:none;width:100vw;aspect-ratio:1493/640;-webkit-mask-image:linear-gradient(180deg,transparent 0,#000 16%);mask-image:linear-gradient(180deg,transparent 0,#000 16%)}
.kb{position:absolute;inset:0;animation:kb 32s ease-in-out infinite alternate}
.kb.b{animation-name:kb2}
@keyframes kb{0%{transform:scale(1)}100%{transform:scale(1.035) translate(-.5%,-.4%)}}
@keyframes kb2{0%{transform:scale(1.03) translate(-.4%,0)}100%{transform:scale(1)}}
.paused .kb{animation-play-state:paused}
.frame img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;-webkit-user-drag:none;user-select:none;filter:saturate(1.08) contrast(1.03)}
.night{transition:opacity .12s linear}
.planbg{background:radial-gradient(ellipse at 40% 45%,#26314A 0%,#121A2B 70%)}

.pin{position:absolute;transform:translate(-50%,-50%);z-index:3;transition:opacity .35s}
.scene.out .pin{opacity:0;pointer-events:none}
.dot{width:44px;height:44px;border-radius:50%;background:var(--gold);border:3px solid #fff;color:#fff;font:800 15px 'Manrope';display:flex;align-items:center;justify-content:center;box-shadow:0 8px 22px rgba(0,0,0,.4);cursor:pointer;position:relative;transition:transform .3s}
.dot:before{content:'';position:absolute;inset:-10px;border-radius:50%;border:2px solid rgba(255,206,110,.95);animation:pulse 2.2s ease-out infinite}
@keyframes pulse{0%{transform:scale(.75);opacity:1}100%{transform:scale(1.7);opacity:0}}
.pin:hover .dot{transform:scale(1.14)}
.label{position:absolute;left:56px;top:50%;transform:translateY(-50%);white-space:nowrap;background:#fff;border-radius:30px;padding:8px 14px;font:700 12.5px 'Manrope';color:var(--navy);box-shadow:0 8px 22px rgba(0,0,0,.25);pointer-events:none}
.tag{position:absolute;left:56px;top:50%;transform:translateY(-50%) translateX(-6px);width:310px;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 20px 50px rgba(0,0,0,.35);opacity:0;pointer-events:none;transition:all .35s ease}
.pin:hover .tag{opacity:1;transform:translateY(-50%) translateX(0)}
.pin:hover .label{opacity:0}
.frame .tag img{position:static;width:100%;height:110px;object-fit:cover;display:block}
.tag .tb{padding:12px 16px 14px}
.tag .tn{font-family:'DM Serif Display',serif;font-size:21px;line-height:1.1;margin:4px 0 2px}
.tag .ts{font-size:12px;color:var(--muted)}
.tag .tp{display:flex;justify-content:space-between;align-items:center;margin-top:10px}
.tag .tp b{font-size:19px;font-weight:800}
.tag .go{font-size:11px;font-weight:800;color:var(--gold2);letter-spacing:1px;text-transform:uppercase;margin-top:8px}
.pin.left .label,.pin.left .tag{left:auto;right:56px}
.pin.up .label{left:50%;right:auto;top:auto;bottom:54px;transform:translateX(-50%)}
.pin.left .tag{transform:translateY(-50%) translateX(6px)}
.pin.left:hover .tag{transform:translateY(-50%) translateX(0)}
.pin.low .tag{top:auto;bottom:-24px;transform:translateX(-6px)}
.pin.low:hover .tag{transform:none}
.pin.low.left .tag{transform:translateX(6px)}
.pin.low.left:hover .tag{transform:none}
.tag .pill{white-space:nowrap;font-size:10px;padding:6px 10px}

.pill{display:inline-flex;align-items:center;gap:8px;padding:7px 13px;border-radius:40px;font-size:11px;font-weight:800;letter-spacing:1px;text-transform:uppercase;border:1.5px solid}
.pill i{width:8px;height:8px;border-radius:50%;background:currentColor;box-shadow:0 0 10px currentColor}
.pill.green{color:var(--green);border-color:rgba(22,163,74,.4);background:rgba(22,163,74,.08)}
.pill.amber{color:#D97706;border-color:rgba(245,158,11,.5);background:rgba(245,158,11,.10)}
.pill.red{color:var(--red);border-color:rgba(225,29,72,.4);background:rgba(225,29,72,.07)}
.fdot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}

header{position:fixed;left:0;right:0;top:0;height:74px;display:flex;align-items:center;justify-content:space-between;padding:0 30px;z-index:20;pointer-events:none}
header>*{pointer-events:auto}
.logo{display:flex;align-items:center;gap:14px;background:var(--glass);backdrop-filter:blur(14px);border-radius:40px;padding:10px 20px;box-shadow:0 8px 24px rgba(0,0,0,.18);cursor:pointer}
.logo b{font-family:'DM Serif Display',serif;font-weight:400;font-size:20px;letter-spacing:5px}
.logo b span{color:var(--gold)}
.logo small{font-size:9.5px;font-weight:700;letter-spacing:2px;color:var(--muted);text-transform:uppercase;border-left:1px solid var(--line);padding-left:14px}
nav{display:flex;gap:6px;background:var(--glass);backdrop-filter:blur(14px);border-radius:40px;padding:6px;box-shadow:0 8px 24px rgba(0,0,0,.18)}
nav button{border:none;background:none;padding:9px 16px;border-radius:30px;font-size:11.5px;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;color:var(--navy);transition:all .25s}
nav button:hover{background:#F3EFE7}
nav button.on{background:var(--gold);color:#fff;box-shadow:0 4px 12px rgba(201,138,43,.4)}
nav button.on:hover{background:var(--gold2)}

.crumbs{position:fixed;left:30px;top:86px;z-index:19;display:flex;gap:6px;align-items:center;opacity:0;transform:translateY(-6px);transition:all .5s;pointer-events:none}
.crumbs.on{opacity:1;transform:none;pointer-events:auto}
.crumbs button{border:none;background:var(--glass);backdrop-filter:blur(12px);border-radius:30px;padding:8px 14px;font-size:11.5px;font-weight:700;color:var(--navy);box-shadow:0 6px 18px rgba(0,0,0,.15)}
.crumbs button:hover{background:var(--gold);color:#fff}
.crumbs span{color:#fff;font-weight:800;text-shadow:0 1px 6px rgba(0,0,0,.5)}
.crumbs button.cur{background:var(--navy);color:#fff}

.intro{position:fixed;right:30px;top:92px;width:430px;max-height:calc(100vh - 116px);overflow:auto;z-index:15;background:var(--glass);backdrop-filter:blur(16px);border-radius:22px;padding:22px 26px 16px;box-shadow:0 24px 60px rgba(0,0,0,.28);transition:opacity .6s,transform .7s cubic-bezier(.2,.7,.2,1)}
.intro.off{opacity:0;transform:translateX(40px);pointer-events:none}
.intro{background:rgba(255,255,255,.84)}
.intro.mini .body{display:none}
.intro.dim{opacity:0;pointer-events:none}
.ibtn{position:absolute;right:14px;top:14px;width:32px;height:32px;border-radius:50%;border:none;background:#F3EFE7;color:var(--navy);font-size:16px;font-weight:800;line-height:1;transition:all .25s}
.ibtn:hover{background:var(--gold);color:#fff}
.intro h1{font-family:'DM Serif Display',serif;font-weight:400;font-size:36px;line-height:1.05;margin:8px 0 8px}
.intro h1 em{color:var(--gold2)}
.intro p{font-size:13px;line-height:1.6;color:#374151}
.stats{display:grid;grid-template-columns:repeat(4,1fr);margin:12px 0 4px;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.stats div{padding:9px 6px 8px 0}
.stats b{display:block;font-size:18px;font-weight:800;letter-spacing:-.5px}
.stats span{font-size:9px;font-weight:700;letter-spacing:1.2px;color:var(--muted);text-transform:uppercase;line-height:1.3;display:block;margin-top:3px}
.list{margin-top:6px}
.row{display:flex;gap:12px;align-items:center;padding:7px 8px;border-radius:14px;cursor:pointer;transition:background .25s}
.row:hover{background:#F6F1E7}
.row img{width:58px;height:40px;object-fit:cover;border-radius:10px}
.row .rn{font-family:'DM Serif Display',serif;font-size:16.5px;line-height:1.1}
.row .rs{font-size:11.5px;color:var(--muted);margin-top:2px}
.row .rp{margin-left:auto;text-align:right}
.row .rp b{display:block;font-size:15px;font-weight:800}
.row .rp small{font-size:10px;font-weight:700;color:var(--muted)}
.bigbtn{display:block;width:100%;border:none;background:var(--gold);color:#fff;border-radius:40px;padding:14px 18px;font-size:12px;font-weight:800;letter-spacing:1.6px;text-transform:uppercase;box-shadow:0 10px 24px rgba(201,138,43,.38);transition:all .25s}
.bigbtn:hover{background:var(--gold2);transform:translateY(-1px)}
.ghost{display:block;width:100%;border:1.5px solid var(--line);background:#fff;color:var(--navy);border-radius:40px;padding:12px 18px;font-size:11.5px;font-weight:800;letter-spacing:1.4px;text-transform:uppercase;transition:all .25s}
.ghost:hover{border-color:var(--gold);color:var(--gold2)}

.panel{position:fixed;right:24px;top:92px;bottom:24px;width:390px;z-index:15;background:var(--glass);backdrop-filter:blur(16px);border-radius:22px;box-shadow:0 24px 60px rgba(0,0,0,.28);overflow:auto;padding:26px 26px 22px;transform:translateX(440px);transition:transform .8s cubic-bezier(.2,.7,.2,1)}
.panel.on{transform:none}
.panel h2{font-family:'DM Serif Display',serif;font-weight:400;font-size:34px;line-height:1.05;margin:8px 0 6px}
.panel .ln{font-size:13.5px;color:var(--muted)}
.pricebox{margin:18px 0 14px;padding:16px 18px;border-radius:16px;background:#FBF7EF}
.pricebox .lbl{font-size:10px;font-weight:800;letter-spacing:1.6px;color:var(--muted);text-transform:uppercase}
.pricebox .ask{font-size:32px;font-weight:800;letter-spacing:-1px;margin:2px 0 8px}
.pricebox .est{font-size:13px;color:#374151;margin-top:8px}
.pricebox .est b{font-weight:800}
.specs{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:16px}
.specs div{background:#fff;border:1px solid var(--line);border-radius:12px;padding:10px 10px}
.specs b{display:block;font-size:16px;font-weight:800}
.specs span{font-size:9.5px;font-weight:700;letter-spacing:1px;color:var(--muted);text-transform:uppercase}
.views{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;background:#F3EFE7;border-radius:40px;padding:5px;margin:4px 0 14px}
.views button{border:none;background:none;border-radius:30px;padding:9px 4px;font-size:11px;font-weight:800;letter-spacing:1px;text-transform:uppercase;color:var(--muted);transition:all .25s}
.views button.on{background:#fff;color:var(--navy);box-shadow:0 3px 10px rgba(20,33,61,.12)}
.rooms .rr{display:flex;align-items:center;gap:12px;padding:9px 8px;border-radius:12px;cursor:pointer;transition:background .2s}
.rooms .rr:hover,.rooms .rr.on{background:#F6F1E7}
.rooms .rr i{width:28px;height:28px;border-radius:50%;background:var(--gold);color:#fff;font:800 12px 'Manrope';display:flex;align-items:center;justify-content:center;font-style:normal;flex:none}
.rooms .rr b{font-size:13.5px;font-weight:700}
.rooms .rr small{display:block;font-size:11.5px;color:var(--muted);font-weight:500}
.story{font-size:13px;line-height:1.7;color:#4B5563;margin-top:14px}

.dock{position:fixed;left:30px;bottom:26px;z-index:16;display:flex;align-items:center;gap:14px;background:var(--glass);backdrop-filter:blur(14px);border-radius:40px;padding:10px 18px 10px 10px;box-shadow:0 12px 30px rgba(0,0,0,.25);opacity:0;transform:translateY(10px);transition:all .5s;pointer-events:none}
.dock.on{opacity:1;transform:none;pointer-events:auto}
.play{width:38px;height:38px;border-radius:50%;border:none;background:var(--gold);color:#fff;font-size:12px;box-shadow:0 6px 16px rgba(201,138,43,.45)}
.dock .t{font-size:11px;font-weight:800;letter-spacing:1.2px;text-transform:uppercase}
input[type=range]{-webkit-appearance:none;appearance:none;height:6px;border-radius:6px;outline:none;background:#E5E0D6}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;border:4px solid var(--gold);box-shadow:0 2px 8px rgba(0,0,0,.25);cursor:pointer}
input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:#fff;border:4px solid var(--gold);cursor:pointer}
#dn{width:200px;background:linear-gradient(90deg,#FFC94D,#FF8A3D 50%,#3B4F9B)}
.tabs{display:flex;gap:4px}
.tabs button{border:none;background:none;border-radius:30px;padding:9px 14px;font-size:11px;font-weight:800;letter-spacing:1px;text-transform:uppercase;color:var(--muted)}
.tabs button.on{background:var(--navy);color:#fff}
.tabs button:hover:not(.on){color:var(--gold2)}

.cap{position:fixed;left:30px;bottom:96px;z-index:16;color:#fff;max-width:520px;opacity:0;transform:translateY(10px);transition:all .6s;pointer-events:none;text-shadow:0 2px 20px rgba(0,0,0,.55)}
.cap.on{opacity:1;transform:none}
.cap .e{font-size:11px;font-weight:800;letter-spacing:2.4px;text-transform:uppercase;color:#FFD58A}
.cap .t{font-family:'DM Serif Display',serif;font-size:48px;line-height:1.02;margin-top:6px}
.cap .n{font-size:14px;font-weight:500;margin-top:6px;opacity:.95}

.zoom{position:fixed;left:30px;top:50%;transform:translateY(-50%);z-index:16;display:flex;flex-direction:column;gap:8px;background:var(--glass);backdrop-filter:blur(14px);padding:7px;border-radius:40px;box-shadow:0 10px 28px rgba(0,0,0,.25)}
.zoom button{width:38px;height:38px;border-radius:50%;border:none;background:transparent;color:var(--navy);font-size:17px;font-weight:800;transition:all .25s}
.zoom button:hover{background:var(--gold);color:#fff}
.hint{position:fixed;left:50%;bottom:30px;transform:translateX(-50%);z-index:14;background:rgba(20,33,61,.72);color:#fff;font-size:11.5px;font-weight:600;padding:9px 16px;border-radius:30px;backdrop-filter:blur(8px);transition:opacity .8s;pointer-events:none}

#veil{position:fixed;inset:0;background:rgba(14,22,38,.45);z-index:30;opacity:0;pointer-events:none;transition:opacity .5s}
#veil.on{opacity:1;pointer-events:auto}
#sheet{position:fixed;left:50%;bottom:0;width:min(1180px,calc(100vw - 40px));height:calc(100vh - 34px);transform:translate(-50%,105%);z-index:31;background:#F7F5F0;border-radius:26px 26px 0 0;box-shadow:0 -20px 60px rgba(0,0,0,.35);transition:transform .75s cubic-bezier(.2,.75,.15,1);display:flex;flex-direction:column}
#sheet.on{transform:translate(-50%,0)}
.sheethead{display:flex;align-items:center;gap:16px;padding:18px 28px;border-bottom:1px solid var(--line);background:#fff;border-radius:26px 26px 0 0}
.sheethead img{width:84px;height:54px;object-fit:cover;border-radius:10px}
.sheethead .st{font-family:'DM Serif Display',serif;font-size:28px;line-height:1.1}
.sheethead .close{margin-left:auto;width:42px;height:42px;border-radius:50%;border:none;background:#F3EFE7;font-size:18px;font-weight:800;color:var(--navy)}
.sheethead .close:hover{background:var(--navy);color:#fff}
.sheetbody{overflow:auto;padding:26px 28px 60px;flex:1;scroll-behavior:smooth}
.card{background:#fff;border-radius:18px;box-shadow:0 8px 28px rgba(20,33,61,.07);padding:24px 26px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.verdict{display:grid;grid-template-columns:1.1fr 1fr;gap:0;padding:0;overflow:hidden}
.verdict>div{padding:26px 30px}
.verdict>div+div{border-left:1px solid var(--line);background:#FFFDF8}
.huge{font-size:60px;font-weight:800;letter-spacing:-2px;line-height:1;margin:10px 0 10px}
.mid{font-size:30px;font-weight:800;letter-spacing:-1px;margin:6px 0 10px}
.txt{font-size:14px;line-height:1.65;color:#374151}
.txt b{font-weight:800;color:var(--navy)}
.sec{margin:34px 0 12px}
.sec h3{font-family:'DM Serif Display',serif;font-weight:400;font-size:30px;margin-top:4px}
.kv{display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid var(--line);font-size:13.5px}
.kv span{color:var(--muted)}
.kv b{font-weight:800;font-variant-numeric:tabular-nums}
.kv b.g{color:var(--green)}
.rangebar{position:relative;height:168px;margin:8px 8px 0}
.track{position:absolute;left:0;right:0;top:60px;height:30px;border-radius:30px;background:#F1ECE2;overflow:hidden}
.band{position:absolute;top:0;bottom:0}
.mark{position:absolute;top:44px;width:3px;height:62px;background:var(--navy);border-radius:3px;transform:translateX(-50%)}
.mark span{position:absolute;top:66px;left:50%;transform:translateX(-50%);white-space:nowrap;font-size:12.5px;font-weight:800}
.askm{position:absolute;top:47px;transform:translateX(-50%);text-align:center}
.askm i{display:block;width:22px;height:22px;margin:0 auto;transform:rotate(45deg) translate(9px,9px);border:3px solid #fff;box-shadow:0 4px 10px rgba(0,0,0,.25);border-radius:4px}
.askm span{position:absolute;bottom:44px;left:50%;transform:translateX(-50%);white-space:nowrap;font-size:12.5px;font-weight:800}
.axis{position:absolute;left:0;right:0;top:146px;display:flex;justify-content:space-between;font-size:11px;color:var(--muted);font-weight:600}
.legend{display:flex;gap:16px;font-size:11.5px;color:var(--muted);font-weight:600;margin-top:4px}
.legend i{display:inline-block;width:14px;height:10px;border-radius:3px;margin-right:6px;vertical-align:middle}
.bars{display:flex;align-items:flex-end;gap:22px;height:170px;margin-top:18px;padding:0 6px;border-bottom:1px solid var(--line)}
.bgrp{flex:1;display:flex;flex-direction:column;align-items:center;height:100%;justify-content:flex-end}
.bpair{display:flex;gap:6px;align-items:flex-end;height:100%;width:100%;justify-content:center}
.bar{width:34%;border-radius:8px 8px 0 0;position:relative;transition:height 1s cubic-bezier(.2,.7,.2,1)}
.bar span{position:absolute;top:-20px;left:50%;transform:translateX(-50%);font-size:11px;font-weight:800;white-space:nowrap}
.blab{font-size:11.5px;font-weight:700;color:var(--muted);margin-top:8px;height:16px}
.cmpbox{display:grid;grid-template-columns:1fr 1fr;border:1px solid var(--line);border-radius:14px;overflow:hidden;margin:14px 0 6px}
.cmpbox div{padding:14px 16px}
.cmpbox div+div{border-left:1px solid var(--line);background:#FFFBF2}
.cmpbox span{font-size:10px;font-weight:800;letter-spacing:1.2px;color:var(--muted);text-transform:uppercase}
.cmpbox b{display:block;font-size:26px;font-weight:800;letter-spacing:-1px;margin-top:4px}
.drv{display:grid;grid-template-columns:170px 1fr 70px;align-items:center;gap:14px;padding:9px 0;border-bottom:1px solid var(--line)}
.drv .dn{font-size:13.5px;font-weight:700}
.drv .dt{position:relative;height:16px;background:#F3EFE7;border-radius:10px}
.drv .dt:after{content:'';position:absolute;left:50%;top:-4px;bottom:-4px;width:2px;background:rgba(20,33,61,.25)}
.drv .db{position:absolute;top:0;bottom:0;border-radius:10px;transition:all 1s cubic-bezier(.2,.7,.2,1)}
.drv .dv{font-size:13.5px;font-weight:800;text-align:right;font-variant-numeric:tabular-nums}
.flow{display:flex;align-items:center;gap:14px;margin:6px 0 16px;flex-wrap:wrap}
.flow .fb{background:#F6F1E7;border-radius:14px;padding:12px 16px}
.flow .fb span{display:block;font-size:10px;font-weight:800;letter-spacing:1.2px;color:var(--muted);text-transform:uppercase}
.flow .fb b{font-size:22px;font-weight:800;letter-spacing:-.5px}
.flow .arr{font-size:22px;color:var(--gold)}
table{width:100%;border-collapse:collapse;font-size:13px}
th{text-align:left;font-size:10px;font-weight:800;letter-spacing:1.2px;text-transform:uppercase;color:var(--muted);padding:10px 10px;border-bottom:1.5px solid var(--line)}
td{padding:12px 10px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
tr:hover td{background:#FBF7EF}
td.p{font-weight:800;color:var(--gold2);font-size:14px}
.wi label{display:block;font-size:10.5px;font-weight:800;letter-spacing:1.2px;color:var(--muted);text-transform:uppercase;margin:14px 0 8px}
.wi label b{float:right;color:var(--navy);font-size:12.5px;letter-spacing:0}
.wi input[type=range]{width:100%}
.seg{display:flex;gap:6px;background:#F3EFE7;border-radius:30px;padding:4px;width:max-content}
.seg button{border:none;background:none;border-radius:30px;padding:8px 18px;font-size:12px;font-weight:800;color:var(--muted)}
.seg button.on{background:#fff;color:var(--navy);box-shadow:0 3px 10px rgba(20,33,61,.12)}
.sw{display:flex;align-items:center;gap:10px;margin-top:16px;font-size:12.5px;font-weight:700;cursor:pointer}
.sw i{width:42px;height:24px;border-radius:20px;background:#D8D2C6;position:relative;transition:background .3s;flex:none}
.sw i:after{content:'';position:absolute;left:3px;top:3px;width:18px;height:18px;border-radius:50%;background:#fff;transition:left .3s;box-shadow:0 1px 4px rgba(0,0,0,.2)}
.sw.on i{background:var(--gold)}
.sw.on i:after{left:21px}
.form{display:grid;grid-template-columns:repeat(4,1fr);gap:14px 18px}
.form .f label{display:block;font-size:10.5px;font-weight:800;letter-spacing:1.1px;color:var(--muted);text-transform:uppercase;margin-bottom:6px}
.form .f input,.form .f select{width:100%;border:1.5px solid var(--line);background:#fff;border-radius:12px;padding:11px 12px;font:600 14px 'Manrope';color:var(--navy);outline:none}
.form .f input:focus,.form .f select:focus{border-color:var(--gold)}
.form .full{grid-column:span 2}
.fade-up{animation:fu .7s cubic-bezier(.2,.7,.2,1) both}
@keyframes fu{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
#loader{position:fixed;inset:0;z-index:50;background:#F7F5F0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px;transition:opacity .9s}
#loader b{font-family:'DM Serif Display',serif;font-weight:400;font-size:34px;letter-spacing:8px}
#loader b span{color:var(--gold)}
#loader .lb{width:220px;height:3px;background:#E8E2D6;border-radius:3px;overflow:hidden}
#loader .lb i{display:block;height:100%;width:0;background:var(--gold);transition:width .3s}
#loader small{font-size:11px;font-weight:700;letter-spacing:2px;color:var(--muted);text-transform:uppercase}
@media (max-width:1100px){.intro{width:380px}.panel{width:340px}.frame.plan{left:calc((100vw - 370px)/2);width:min(calc(100vw - 420px),calc((100vh - 170px)*16/9))}}
</style></head><body>

<div id="loader"><b>SILA<span>◆</span>VALUE</b><div class="lb"><i id="lbar"></i></div><small id="ltext">Loading residences</small></div>

<div id="viewport"><div id="cam"></div></div>

<header>
  <div class="logo" id="logo"><b>SILA<span>◆</span>VALUE</b><small>Private Residences · Nakhon Sila</small></div>
  <nav><button id="nav-res" class="on">Residences</button><button id="nav-model">Our model</button><button id="nav-own">Value a home</button></nav>
</header>
<div class="crumbs" id="crumbs"></div>

<div class="intro" id="intro"></div>
<aside class="panel" id="panel"></aside>
<div class="cap" id="cap"><div class="e" id="cape"></div><div class="t" id="capt"></div><div class="n" id="capn"></div></div>
<div class="dock" id="dock"></div>
<div class="zoom" id="zoom"><button id="zin" title="Zoom in">+</button><button id="zout" title="Zoom out">−</button><button id="zreset" title="Reset view">⤢</button></div>
<div class="hint" id="hint">Hover a pin to preview · scroll to zoom · drag to look around</div>

<div id="veil"></div>
<div id="sheet"><div class="sheethead" id="sheethead"></div><div class="sheetbody" id="sheetbody"></div></div>

<script>
var D = __DATA__;
var $ = function(id){ return document.getElementById(id); };
function el(tag, cls, html){ var e = document.createElement(tag); if(cls) e.className = cls; if(html !== undefined) e.innerHTML = html; return e; }
function bm(v){ return '฿' + (v / 1e6).toFixed(2) + 'M'; }
function bt(v){ return '฿' + Math.round(v).toLocaleString('en-US'); }
function pct(v, d){ return (v * 100).toFixed(d === undefined ? 1 : d) + '%'; }
function sgn(v, d){ return (v >= 0 ? '+' : '−') + Math.abs(v * 100).toFixed(d === undefined ? 1 : d) + '%'; }

var NUM = ['floor_area_sqm','land_area_sqm','bedrooms','bathrooms','building_age_years','recently_renovated','floor_level','parking_spaces','distance_cbd_km','distance_station_km','distance_park_km','school_quality_score','flood_risk_score','road_noise_db'];

function features(r){
  var condo = r.property_type == 'Condominium' ? 1 : 0;
  var fam = condo ? 0 : 1;
  var age = +r.building_age_years;
  var la = Math.log(+r.floor_area_sqm);
  var ns = Math.exp(-r.distance_station_km);
  var vd = new Date(r.valuation_date + 'T00:00:00Z');
  var days = Math.round((vd - new Date('2022-01-01T00:00:00Z')) / 86400000);
  var f = {};
  NUM.forEach(function(k){ f[k] = +r[k]; });
  f.log_floor_area = la; f.condo_x_area = condo * la; f.near_station = ns; f.condo_x_station = condo * ns;
  f.age_after_20 = Math.max(age - 20, 0); f.reno_x_age = r.recently_renovated * Math.min(age, 20);
  f.family_x_school = fam * r.school_quality_score; f.high_flood_risk = r.flood_risk_score > 75 ? 1 : 0;
  f.excess_noise = Math.max(r.road_noise_db - 60, 0); f.years_since_2022 = days / 365.25;
  f.after_2024_transit = (vd >= new Date('2024-01-01T00:00:00Z') && (r.district == 'East Transit' || r.district == 'University Quarter')) ? 1 : 0;
  return D.cols.map(function(c){
    if(c in f) return f[c];
    var cats = ['property_type','district','quality_grade'];
    for(var i = 0; i < cats.length; i++){
      var p = cats[i] + '_';
      if(c.indexOf(p) == 0) return r[cats[i]] == c.slice(p.length) ? 1 : 0;
    }
    return 0;
  });
}

function estimate(r){
  var x = features(r);
  var lg = D.intercept;
  for(var i = 0; i < x.length; i++) lg += D.coef[i] * x[i];
  var v = Math.exp(lg), q = D.quant[r.property_type];
  return {value:v, x:x, lo95:v*Math.exp(q[0]), lo80:v*Math.exp(q[1]), lo50:v*Math.exp(q[2]), hi50:v*Math.exp(q[3]), hi80:v*Math.exp(q[4]), hi95:v*Math.exp(q[5])};
}

function verdict(ask, e){
  var gap = ask / e.value - 1, w = gap >= 0 ? 'above' : 'below';
  if(ask >= e.lo50 && ask <= e.hi50) return {c:'green', t:'Fairly priced', s:'The asking price is <b>' + pct(Math.abs(gap)) + ' ' + w + '</b> our estimate, comfortably inside the range where half of similar homes sell.'};
  if(ask >= e.lo80 && ask <= e.hi80) return {c:'amber', t:'Worth a closer look', s:'The asking price is <b>' + pct(Math.abs(gap)) + ' ' + w + '</b> our estimate. Still plausible, but ask the seller what justifies the ' + (gap >= 0 ? 'premium' : 'discount') + '.'};
  if(ask > e.hi80) return {c:'red', t:'Investigate first', s:'The asking price is <b>' + pct(gap) + ' above</b> our estimate, beyond the range where 80% of similar homes sell. Ask for evidence before you proceed.'};
  return {c:'red', t:'Unusually low', s:'The asking price is <b>' + pct(Math.abs(gap)) + ' below</b> our estimate, beyond the 80% range. Check condition, title and how urgently the owner must sell.'};
}
var FCOL = {green:'#16A34A', amber:'#F59E0B', red:'#E11D48'};

function drivers(r, e){
  var ref = D.ref[r.property_type], out = {};
  D.groups.forEach(function(g){ out[g] = 0; });
  for(var i = 0; i < e.x.length; i++){ var g = D.colGroup[i]; if(g) out[g] += D.coef[i] * (e.x[i] - ref[i]); }
  var parts = D.groups.map(function(g){ return [g, out[g]]; });
  var sum = parts.reduce(function(a, p){ return a + p[1]; }, 0);
  return {base: e.value / Math.exp(sum), parts: parts};
}

var MK = D.market;
function compValue(r){
  var t = D.types.indexOf(r.property_type), d = D.districts.indexOf(r.district);
  var pool = MK.filter(function(m){ return m[10] == 1 && m[2] == t && m[3] == d; });
  if(pool.length < 10) pool = MK.filter(function(m){ return m[10] == 1 && m[2] == t; });
  var la = Math.log(r.floor_area_sqm);
  pool = pool.map(function(m){ return [Math.abs(Math.log(m[4]) - la), m[9] / m[4]]; }).sort(function(a, b){ return a[0] - b[0]; }).slice(0, 10);
  var pp = pool.map(function(p){ return p[1]; }).sort(function(a, b){ return a - b; });
  var med = pp.length % 2 ? pp[(pp.length - 1) / 2] : (pp[pp.length / 2 - 1] + pp[pp.length / 2]) / 2;
  return med * r.floor_area_sqm;
}
function comparables(r){
  var t = D.types.indexOf(r.property_type), d = D.districts.indexOf(r.district);
  var pool = MK.filter(function(m){ return m[2] == t && m[3] == d; });
  if(pool.length < 6) pool = MK.filter(function(m){ return m[2] == t; });
  var la = Math.log(r.floor_area_sqm);
  return pool.map(function(m){ return [Math.abs(Math.log(m[4]) - la) + 0.02 * Math.abs(m[7] - r.building_age_years) + (m[8] != r.quality_grade ? 0.15 : 0), m]; })
    .sort(function(a, b){ return a[0] - b[0]; }).slice(0, 6).map(function(p){ return p[1]; });
}
function bandOf(v){ return v < 3e6 ? D.bands[0] : v < 5e6 ? D.bands[1] : v < 8e6 ? D.bands[2] : D.bands[3]; }

var cam = $('cam'), vp = $('viewport');
var S = {}, cur = null, home = null, mode = 'city';
var images = [];

function makeScene(id, frameCls, inner){
  var s = el('div', 'scene'); s.id = 'sc-' + id;
  var i = el('div', 'inner'); var f = el('div', 'frame ' + frameCls); f.innerHTML = inner;
  i.appendChild(f); s.appendChild(i); cam.appendChild(s); S[id] = s; return f;
}

var city = makeScene('city', 'city', '<div class="kb"><img src="' + D.hero + '"></div>');
document.getElementById('sc-city').style.background = 'linear-gradient(180deg,' + D.sky + ' 0%, ' + D.sky + ' 100%)';
var cityKb = city.querySelector('.kb');
D.homes.forEach(function(h, k){
  var e = estimate(h.row), v = verdict(h.asking, e);
  h.est = e; h.ver = v;
  var p = el('div', 'pin' + (h.pin.x > 70 ? ' left' : '') + (h.pin.y > 55 ? ' low' : ''));
  p.style.left = h.pin.x + '%'; p.style.top = h.pin.y + '%';
  p.innerHTML = '<div class="dot">' + (k + 1) + '</div><div class="label">' + h.name + ' · ' + bm(h.asking) + '</div>' +
    '<div class="tag"><img src="' + h.day + '"><div class="tb"><div class="eyebrow">' + h.tag + ' · ' + h.row.district + '</div>' +
    '<div class="tn">' + h.name + '</div><div class="ts">' + specLine(h.row) + '</div>' +
    '<div class="tp"><b>' + bm(h.asking) + '</b><span class="pill ' + v.c + '"><i></i>' + v.t + '</span></div><div class="go">Click to step inside →</div></div></div>';
  p.querySelector('.dot').addEventListener('click', function(ev){ ev.stopPropagation(); openHome(k); });
  p.addEventListener('mouseenter', function(){ $('intro').classList.add('dim'); });
  p.addEventListener('mouseleave', function(){ $('intro').classList.remove('dim'); });
  p.addEventListener('pointerdown', function(ev){ ev.stopPropagation(); });
  cityKb.appendChild(p);

  makeScene(h.id + '-ext', 'cover', '<div class="kb"><img src="' + h.day + '"><img class="night" src="' + h.night + '" style="opacity:0"></div>');
  var pf = makeScene(h.id + '-plan', 'plan', '<img src="' + h.plan + '">');
  S[h.id + '-plan'].classList.add('planbg');
  h.rooms.forEach(function(r, i){
    var hp = el('div', 'pin up');
    hp.style.left = r.x + '%'; hp.style.top = r.y + '%';
    hp.innerHTML = '<div class="dot">' + (i + 1) + '</div><div class="label">' + r.name + '</div>';
    hp.querySelector('.dot').addEventListener('click', function(ev){ ev.stopPropagation(); openRoom(i); });
    hp.addEventListener('pointerdown', function(ev){ ev.stopPropagation(); });
    pf.appendChild(hp);
    makeScene(h.id + '-r' + i, 'cover', '<div class="kb' + (i % 2 ? ' b' : '') + '"><img src="' + r.img + '"></div>');
  });
});

function specLine(r){
  if(r.property_type == 'Condominium') return r.bedrooms + ' bed · ' + r.bathrooms + ' bath · ' + Math.round(r.floor_area_sqm) + ' m² · Floor ' + r.floor_level;
  return r.bedrooms + ' bed · ' + r.bathrooms + ' bath · ' + Math.round(r.floor_area_sqm) + ' m² · Land ' + Math.round(r.land_area_sqm) + ' m²';
}

var sc = 1, tx = 0, ty = 0;
function applyCam(anim){
  cam.style.transition = anim ? 'transform .7s cubic-bezier(.3,.7,.2,1)' : 'none';
  cam.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + sc + ')';
  vp.classList.toggle('paused', sc > 1.01);
}
function clampCam(){ var W = innerWidth, H = innerHeight; tx = Math.min(0, Math.max(W - W * sc, tx)); ty = Math.min(0, Math.max(H - H * sc, ty)); }
function zoomAt(px, py, ns, anim){ ns = Math.max(1, Math.min(4, ns)); tx = px - (px - tx) * ns / sc; ty = py - (py - ty) * ns / sc; sc = ns; clampCam(); applyCam(anim); }
function resetCam(anim){ sc = 1; tx = 0; ty = 0; applyCam(anim); }

var EASE = 'cubic-bezier(.65,0,.2,1)';
function pointOf(sceneId, xp, yp){
  var f = S[sceneId].querySelector('.frame').getBoundingClientRect();
  return [f.left + f.width * xp / 100, f.top + f.height * yp / 100];
}
function setInner(id, tf, origin, dur){
  var i = S[id].querySelector('.inner');
  i.style.transition = dur ? 'transform ' + dur + 's ' + EASE : 'none';
  if(origin) i.style.transformOrigin = origin;
  i.style.transform = tf;
}
function go(id, how, pt){
  if(id == cur) return;
  resetCam(true);
  var prev = cur; cur = id;
  var nx = S[id];
  if(prev){ S[prev].classList.add('out'); setTimeout(function(){ S[prev].classList.remove('out'); }, 1800); }
  nx.classList.remove('out');
  if(how == 'dive' && prev){
    var o = pt ? pt[0] + 'px ' + pt[1] + 'px' : '50% 50%';
    setInner(prev, 'scale(2.8)', o, 1.25);
    setInner(id, 'scale(1.22)', '50% 50%', 0);
    void nx.offsetWidth;
    setTimeout(function(){ show(prev, id); setInner(id, 'scale(1)', null, 1.5); }, 420);
    setTimeout(function(){ setInner(prev, 'none', null, 0); }, 1700);
  } else if(how == 'back' && prev){
    var o2 = pt ? pt[0] + 'px ' + pt[1] + 'px' : '50% 50%';
    setInner(prev, 'scale(1.18)', '50% 50%', 1.0);
    setInner(id, 'scale(2.8)', o2, 0);
    void nx.offsetWidth;
    show(prev, id);
    setInner(id, 'scale(1)', null, 1.3);
    setTimeout(function(){ setInner(prev, 'none', null, 0); }, 1400);
  } else if(how == 'rise' && prev){
    setInner(prev, 'scale(1.25)', '50% 55%', 1.2);
    setInner(id, 'translateY(9%) scale(.82)', '50% 50%', 0);
    void nx.offsetWidth;
    setTimeout(function(){ show(prev, id); setInner(id, 'none', null, 1.3); }, 300);
    setTimeout(function(){ setInner(prev, 'none', null, 0); }, 1600);
  } else {
    setInner(id, 'scale(1.06)', '50% 50%', 0);
    void nx.offsetWidth;
    show(prev, id); setInner(id, 'none', null, 1.2);
  }
}
function show(prev, id){
  if(prev) S[prev].classList.remove('on');
  S[id].classList.add('on');
}

function openHome(k){
  $('intro').classList.remove('dim');
  var h = D.homes[k];
  var pt = cur == 'city' ? pointOf('city', h.pin.x, h.pin.y) : null;
  home = h; mode = 'ext';
  window._dn = 0;
  go(h.id + '-ext', cur == 'city' ? 'dive' : 'fade', pt);
  ui(); setNight(0);
}
function openPlan(){
  var from = mode;
  mode = 'plan';
  if(from == 'room') go(home.id + '-plan', 'back', pointOf(home.id + '-plan', home.rooms[roomIdx].x, home.rooms[roomIdx].y));
  else go(home.id + '-plan', 'rise');
  ui();
}
var roomIdx = 0;
function openRoom(i){
  var from = mode; roomIdx = i; mode = 'room';
  if(from == 'plan') go(home.id + '-r' + i, 'dive', pointOf(home.id + '-plan', home.rooms[i].x, home.rooms[i].y));
  else go(home.id + '-r' + i, from == 'room' ? 'fade' : 'dive', null);
  ui();
}
function openExt(){ mode = 'ext'; go(home.id + '-ext', 'fade'); ui(); }
function goCity(){
  if(mode == 'city') return;
  var pt = null; mode = 'city';
  if(home) pt = pointOf('city', home.pin.x, home.pin.y);
  go('city', 'back', pt); home = null; ui(); setTimeout(fitIntro, 900);
}

function setNight(v){ if(!home) return; S[home.id + '-ext'].querySelector('.night').style.opacity = v / 100; }

function ui(){
  $('intro').classList.toggle('off', mode != 'city');
  $('panel').classList.toggle('on', mode != 'city');
  $('zoom').classList.toggle('wide', mode == 'city');
  var cr = $('crumbs');
  if(mode == 'city'){ cr.classList.remove('on'); $('cap').classList.remove('on'); $('dock').classList.remove('on'); return; }
  var parts = [['Nakhon Sila', goCity], [home.name, openExt]];
  if(mode == 'plan' || mode == 'room') parts.push(['Floor plan', openPlan]);
  if(mode == 'room') parts.push([home.rooms[roomIdx].name, null]);
  cr.innerHTML = '';
  parts.forEach(function(p, i){
    if(i) cr.appendChild(el('span', '', '›'));
    var b = el('button', i == parts.length - 1 ? 'cur' : '', (i == 0 ? '← ' : '') + p[0]);
    if(p[1] && i < parts.length - 1) b.addEventListener('click', p[1]);
    cr.appendChild(b);
  });
  cr.classList.add('on');
  renderPanel();
  var cap = $('cap'); cap.classList.remove('on');
  setTimeout(function(){
    if(mode == 'ext'){ $('cape').textContent = home.tag + ' · ' + home.row.district; $('capt').textContent = home.name; $('capn').textContent = home.line; }
    else if(mode == 'plan'){ $('cape').textContent = 'Floor plan'; $('capt').textContent = ''; $('capn').textContent = ''; }
    else { var r = home.rooms[roomIdx]; $('cape').textContent = 'Room ' + (roomIdx + 1) + ' of ' + home.rooms.length; $('capt').textContent = r.name; $('capn').textContent = r.note; }
    if(mode != 'plan') cap.classList.add('on');
  }, 500);
  var dock = $('dock');
  if(mode == 'ext'){
    dock.innerHTML = '<button class="play" id="play" title="Play day to dusk">▶</button><span class="t">☀ Day</span><input type="range" id="dn" min="0" max="100" value="' + (window._dn || 0) + '"><span class="t">Dusk ☾</span>';
    $('dn').addEventListener('input', function(){ window._dn = +this.value; setNight(this.value); });
    $('play').addEventListener('click', playDusk);
  } else if(mode == 'plan'){
    dock.innerHTML = '<span class="t" style="padding:0 8px">Tap a numbered point to step inside</span>';
  } else {
    var t = '<button class="play" id="bk" title="Back to floor plan">←</button><div class="tabs">';
    home.rooms.forEach(function(r, i){ t += '<button data-i="' + i + '" class="' + (i == roomIdx ? 'on' : '') + '">' + r.name + '</button>'; });
    dock.innerHTML = t + '</div>';
    $('bk').addEventListener('click', openPlan);
    dock.querySelectorAll('.tabs button').forEach(function(b){ b.addEventListener('click', function(){ openRoom(+b.dataset.i); }); });
  }
  dock.classList.add('on');
}
var playing = null;
function playDusk(){
  var s = $('dn'); if(playing){ cancelAnimationFrame(playing); playing = null; return; }
  var st = null, from = +s.value, to = from > 50 ? 0 : 100;
  function step(t){ if(!st) st = t; var p = Math.min(1, (t - st) / 4000), e = p < .5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
    s.value = from + (to - from) * e; window._dn = +s.value; setNight(s.value); if(p < 1) playing = requestAnimationFrame(step); else playing = null; }
  playing = requestAnimationFrame(step);
}

function renderPanel(){
  var h = home, r = h.row, e = h.est, v = h.ver;
  var land = r.land_area_sqm > 0 ? [Math.round(r.land_area_sqm) + ' m²', 'Land'] : ['Floor ' + r.floor_level, 'Level'];
  var html = '<div class="eyebrow">' + h.tag + ' · ' + r.district + '</div><h2>' + h.name + '</h2><div class="ln">' + h.line + '</div>' +
    '<div class="pricebox"><div class="lbl">Asking price</div><div class="ask num">' + bt(h.asking) + '</div>' +
    '<span class="pill ' + v.c + '"><i></i>' + v.t + '</span>' +
    '<div class="est">SilaValue estimate <b>' + bm(e.value) + '</b> · likely ' + bm(e.lo80) + ' – ' + bm(e.hi80) + '</div></div>' +
    '<button class="bigbtn" id="pcheck">Check this price ◆</button>' +
    '<div class="views" style="margin-top:14px"><button data-v="ext" class="' + (mode == 'ext' ? 'on' : '') + '">Exterior</button><button data-v="plan" class="' + (mode == 'plan' ? 'on' : '') + '">Floor plan</button><button data-v="room" class="' + (mode == 'room' ? 'on' : '') + '">Interiors</button></div>' +
    '<div class="specs"><div><b>' + Math.round(r.floor_area_sqm) + ' m²</b><span>Living</span></div><div><b>' + land[0] + '</b><span>' + land[1] + '</span></div><div><b>' + r.bedrooms + ' / ' + r.bathrooms + '</b><span>Bed / bath</span></div>' +
    '<div><b>' + Math.round(r.building_age_years) + ' yrs</b><span>Age</span></div><div><b>' + r.distance_station_km.toFixed(1) + ' km</b><span>Station</span></div><div><b>Grade ' + r.quality_grade + '</b><span>Finish</span></div></div>' +
    '<div class="eyebrow" style="margin-bottom:6px">Step inside</div><div class="rooms">';
  h.rooms.forEach(function(rm, i){ html += '<div class="rr' + (mode == 'room' && roomIdx == i ? ' on' : '') + '" data-i="' + i + '"><i>' + (i + 1) + '</i><div><b>' + rm.name + '</b><small>' + rm.note + '</small></div></div>'; });
  html += '</div><div class="story">' + h.story + '</div>';
  $('panel').innerHTML = html;
  $('pcheck').addEventListener('click', function(){ openCheck(h.name, h.row, h.asking, h.night); });
  $('panel').querySelectorAll('.views button').forEach(function(b){ b.addEventListener('click', function(){
    var t = b.dataset.v; if(t == mode) return;
    if(t == 'ext') openExt(); else if(t == 'plan') openPlan(); else { if(mode == 'ext') openPlan(); setTimeout(function(){ openRoom(0); }, mode == 'plan' ? 0 : 1300); } }); });
  $('panel').querySelectorAll('.rr').forEach(function(b){ b.addEventListener('click', function(){
    var i = +b.dataset.i;
    if(mode == 'ext'){ openPlan(); setTimeout(function(){ openRoom(i); }, 1500); } else openRoom(i); }); });
}

function renderIntro(){
  var s = D.summary;
  var html = '<button class="ibtn" id="itog" title="Show less">−</button><div class="eyebrow">SilaValue Analytics · Nakhon Sila</div><div class="body"><h1>Know what a home is <em>really</em> worth.</h1>' +
    '<p>Step inside the homes we represent, then check any asking price against our valuation model: its range, its reasons, and how far to trust it.</p>' +
    '<div class="stats"><div><b>' + s.n_all.toLocaleString('en-US') + '</b><span>Sales analysed</span></div><div><b>' + pct(s.lr_med) + '</b><span>Typical error</span></div>' +
    '<div><b>' + s.lr_r2.toFixed(2) + '</b><span>R² unseen sales</span></div><div><b>−' + pct(1 - s.lr_mae / s.cmp_mae, 0) + '</b><span>Error vs comparables</span></div></div></div>' +
    '<div class="eyebrow" style="margin-top:14px">The collection</div><div class="list">';
  D.homes.forEach(function(h, k){
    html += '<div class="row" data-k="' + k + '"><img src="' + h.day + '"><div><div class="rn">' + h.name + '</div><div class="rs">' + h.tag + ' · ' + h.row.district + '</div></div>' +
      '<div class="rp"><b>' + bm(h.asking) + '</b><small><span class="fdot" style="background:' + FCOL[h.ver.c] + '"></span>' + h.ver.t + '</small></div></div>';
  });
  html += '</div><div class="ts" style="font-size:11.5px;color:var(--muted);margin-top:6px;text-align:center">Or hover the gold pins on the city to preview each home</div>';
  $('intro').innerHTML = html;
  $('intro').querySelectorAll('.row').forEach(function(r){ r.addEventListener('click', function(){ openHome(+r.dataset.k); }); });
  $('itog').addEventListener('click', function(){ manualIntro = true; setMini(!$('intro').classList.contains('mini')); });
}

var manualIntro = false;
function setMini(on){ $('intro').classList.toggle('mini', on); $('itog').textContent = on ? '+' : '−'; $('itog').title = on ? 'Show more' : 'Show less'; }
function fitIntro(){
  if(mode != 'city' || manualIntro) return;
  setMini(false);
  var r = $('intro').getBoundingClientRect(), hit = false;
  document.querySelectorAll('#sc-city .dot').forEach(function(d){
    var b = d.getBoundingClientRect();
    if(b.right > r.left - 12 && b.left < r.right + 12 && b.bottom > r.top - 12 && b.top < r.bottom + 12) hit = true;
  });
  setMini(hit);
}
function setNav(k){ ['res','model','own'].forEach(function(n){ $('nav-' + n).classList.toggle('on', n == k); }); }
function openSheet(headHtml){
  $('sheethead').innerHTML = headHtml + '<button class="close" id="sclose">✕</button>';
  $('sclose').addEventListener('click', closeSheet);
  $('veil').classList.add('on'); $('sheet').classList.add('on');
  $('sheetbody').scrollTop = 0;
}
function closeSheet(){ $('veil').classList.remove('on'); $('sheet').classList.remove('on'); setNav('res'); }
$('veil').addEventListener('click', closeSheet);

function openCheck(title, row, ask, thumb){
  setNav('res');
  openSheet((thumb ? '<img src="' + thumb + '">' : '') + '<div><div class="eyebrow">Price check · ' + row.property_type + ' · ' + row.district + '</div><div class="st">' + title + '</div></div>');
  renderCheck(title, row, ask);
}

function rangeHtml(e, ask, col){
  var lo = Math.min(e.lo95, ask) * 0.95, hi = Math.max(e.hi95, ask) * 1.05;
  function p(v){ return ((v - lo) / (hi - lo) * 100).toFixed(2) + '%'; }
  function w(a, b){ return ((b - a) / (hi - lo) * 100).toFixed(2) + '%'; }
  var ticks = '', n = 5;
  for(var i = 0; i <= n; i++){ ticks += '<span>' + bm(lo + (hi - lo) * i / n) + '</span>'; }
  return '<div class="rangebar"><div class="track">' +
    '<div class="band" style="left:' + p(e.lo95) + ';width:' + w(e.lo95, e.hi95) + ';background:rgba(201,138,43,.18)"></div>' +
    '<div class="band" style="left:' + p(e.lo80) + ';width:' + w(e.lo80, e.hi80) + ';background:rgba(201,138,43,.35)"></div>' +
    '<div class="band" style="left:' + p(e.lo50) + ';width:' + w(e.lo50, e.hi50) + ';background:rgba(201,138,43,.6)"></div></div>' +
    '<div class="mark" style="left:' + p(e.value) + '"><span>Estimate ' + bm(e.value) + '</span></div>' +
    '<div class="askm" style="left:' + p(ask) + '"><span style="color:' + col + '">Asking ' + bm(ask) + '</span><i style="background:' + col + '"></i></div>' +
    '<div class="axis">' + ticks + '</div></div>' +
    '<div class="legend"><span><i style="background:rgba(201,138,43,.6)"></i>50% of similar sales</span><span><i style="background:rgba(201,138,43,.35)"></i>80%</span><span><i style="background:rgba(201,138,43,.18)"></i>95%</span></div>';
}

function renderCheck(title, row, ask){
  var e = estimate(row), v = verdict(ask, e), col = FCOL[v.c];
  var rel = D.rel[row.property_type], band = bandOf(e.value), rb = rel.bands[band];
  var cv = compValue(row), s = D.summary, dr = drivers(row, e);
  var html = '<div class="card verdict fade-up"><div><div class="eyebrow">SilaValue estimate</div><div class="huge">' + bm(e.value) + '</div>' +
    '<div class="txt">Likely range <b>' + bm(e.lo80) + ' – ' + bm(e.hi80) + '</b>, where 80% of similar homes sell.<br>Tighter 50% range ' + bm(e.lo50) + ' – ' + bm(e.hi50) + '.</div></div>' +
    '<div><div class="eyebrow">Asking price</div><div class="mid">' + bt(ask) + '</div><span class="pill ' + v.c + '"><i></i>' + v.t + '</span><div class="txt" style="margin-top:12px">' + v.s + '</div></div></div>' +
    '<div class="card fade-up" style="margin-top:18px;animation-delay:.08s">' + rangeHtml(e, ask, col) + '</div>';

  var bars = '', maxv = 0;
  D.bands.forEach(function(b){ var x = rel.bands[b]; if(x) maxv = Math.max(maxv, x[0], x[1]); });
  D.bands.forEach(function(b){ var x = rel.bands[b]; if(!x) return;
    var on = b == band;
    bars += '<div class="bgrp"><div class="bpair"><div class="bar" style="height:' + (x[1] / maxv * 85) + '%;background:#CBD2DC"><span style="color:#64748B">' + pct(x[1]) + '</span></div>' +
      '<div class="bar" style="height:' + (x[0] / maxv * 85) + '%;background:' + (on ? 'var(--gold)' : 'rgba(201,138,43,.45)') + '"><span>' + pct(x[0]) + '</span></div></div><div class="blab" style="' + (on ? 'color:var(--navy);font-weight:800' : '') + '">' + b + '</div></div>'; });
  html += '<div class="grid2" style="margin-top:18px"><div class="card fade-up" style="animation-delay:.14s"><div class="eyebrow">How far to trust it</div><div class="serif" style="font-size:24px;margin:4px 0 8px">Reliability for this kind of home</div>' +
    '<div class="kv"><span>Typical error · all ' + row.property_type.toLowerCase() + 's</span><b>' + pct(rel.med) + '</b></div>' +
    '<div class="kv"><span>Typical error · ' + band + ' homes</span><b>' + (rb ? pct(rb[0]) : 'n/a') + '</b></div>' +
    '<div class="kv"><span>Estimates within ±10%</span><b>' + pct(rel.w10, 0) + '</b></div>' +
    '<div class="kv"><span>Unseen test sales behind this</span><b>' + (rb ? rb[2] : rel.n) + '</b></div>' +
    '<div class="txt" style="margin-top:10px;font-size:13px">' + (rb && rb[2] >= 40 ? '✓ Plenty of similar sales: the range is well supported.' : '⚠ Few sales at this price level: treat the range as wider than usual.') + '</div>' +
    '<div class="legend" style="margin-top:16px"><span><i style="background:#CBD2DC"></i>Comparable sales</span><span><i style="background:var(--gold)"></i>SilaValue model</span><span style="margin-left:auto">Typical error by price band</span></div>' +
    '<div class="bars">' + bars + '</div></div>' +
    '<div class="card fade-up" style="animation-delay:.2s"><div class="eyebrow">Credible alternative</div><div class="serif" style="font-size:24px;margin:4px 0 8px">Versus a comparable-sales check</div>' +
    '<div class="txt" style="font-size:13px">An agent would take the 10 most similar-sized sales of the same type in the same district and apply their median price per m².</div>' +
    '<div class="cmpbox"><div><span>Comparable sales</span><b style="color:#64748B">' + bm(cv) + '</b></div><div><span>SilaValue model</span><b style="color:var(--gold2)">' + bm(e.value) + '</b></div></div>' +
    '<div class="kv"><span>Average error · comparable sales</span><b>' + bt(s.cmp_mae) + '</b></div>' +
    '<div class="kv"><span>Average error · SilaValue</span><b class="g">' + bt(s.lr_mae) + '</b></div>' +
    '<div class="kv"><span>Within ±10% · comparables → SilaValue</span><b>' + pct(s.cmp_w10, 0) + ' → ' + pct(s.lr_w10, 0) + '</b></div>' +
    '<div class="kv" style="border:none"><span>Error reduction on ' + s.n_val + ' unseen sales</span><b class="g">−' + pct(1 - s.lr_mae / s.cmp_mae, 0) + '</b></div></div></div>';

  var mx = Math.max.apply(null, dr.parts.map(function(p){ return Math.abs(Math.exp(p[1]) - 1); })) || 1;
  var dh = '';
  dr.parts.slice().sort(function(a, b){ return Math.abs(b[1]) - Math.abs(a[1]); }).forEach(function(p){
    var g = Math.exp(p[1]) - 1, w = Math.abs(g) / mx * 50;
    dh += '<div class="drv"><div class="dn">' + p[0] + '</div><div class="dt"><div class="db" style="' + (g >= 0 ? 'left:50%' : 'right:50%') + ';width:' + w + '%;background:' + (g >= 0 ? 'var(--gold)' : '#94A3B8') + '"></div></div><div class="dv" style="color:' + (g >= 0 ? 'var(--gold2)' : '#64748B') + '">' + sgn(g) + '</div></div>';
  });
  html += '<div class="sec"><div class="eyebrow">Why this price</div><h3>What moves the value</h3></div><div class="card fade-up">' +
    '<div class="flow"><div class="fb"><span>Typical ' + row.property_type.toLowerCase() + '</span><b>' + bm(dr.base) + '</b></div><div class="arr">→</div><div class="fb" style="background:#FFF4DF"><span>This home</span><b>' + bm(e.value) + '</b></div>' +
    '<div class="txt" style="font-size:13px;max-width:440px">Each bar compares this home with the average ' + row.property_type.toLowerCase() + ' sold in Nakhon Sila, holding everything else equal. Gold adds value, grey takes it off.</div></div>' + dh + '</div>';

  var comps = comparables(row), tr = '';
  comps.forEach(function(m){ tr += '<tr><td>' + m[0] + '</td><td>' + m[1] + '</td><td>' + D.districts[m[3]] + '</td><td>' + Math.round(m[4]) + ' m²</td><td>' + m[5] + ' / ' + m[6] + '</td><td>' + Math.round(m[7]) + ' yrs</td><td>' + m[8] + '</td><td>' + bt(m[9] / m[4]) + '</td><td class="p">' + bm(m[9]) + '</td></tr>'; });
  html += '<div class="sec"><div class="eyebrow">Evidence</div><h3>Comparable sales nearby</h3></div><div class="card"><table><tr><th>Sale</th><th>Date</th><th>District</th><th>Area</th><th>Bed / bath</th><th>Age</th><th>Grade</th><th>Price / m²</th><th>Sold for</th></tr>' + tr + '</table>' +
    '<div class="txt" style="font-size:12.5px;margin-top:10px">This home: ' + bt(e.value / row.floor_area_sqm) + ' per m² estimated · ' + bt(ask / row.floor_area_sqm) + ' per m² asked.</div></div>';

  html += '<div class="sec"><div class="eyebrow">What if</div><h3>Change the home, watch the value move</h3></div><div class="grid2"><div class="card wi" id="wi"></div><div class="card" id="wo"></div></div>';
  html += '<div class="card" style="margin-top:34px;display:flex;align-items:center;gap:20px"><div><div class="eyebrow">Take it with you</div><div class="serif" style="font-size:26px">Valuation certificate</div><div class="txt" style="font-size:13px">A one-page summary for the client: print it or save it as PDF.</div></div><button class="bigbtn" id="cert" style="width:auto;margin-left:auto;padding:14px 28px">Print certificate ◆</button></div>';
  $('sheetbody').innerHTML = html;
  $('cert').addEventListener('click', function(){ certificate(title, row, ask, e, v, dr); });
  whatIf(row, ask, e);
}

function whatIf(row, ask, e0){
  var w = Object.assign({}, row);
  var a0 = row.floor_area_sqm;
  $('wi').innerHTML =
    '<label>Living area <b id="wa-v"></b></label><input type="range" id="wa" min="' + Math.round(a0 * 0.7) + '" max="' + Math.round(a0 * 1.3) + '" step="1" value="' + a0 + '">' +
    '<label>Distance to station <b id="ws-v"></b></label><input type="range" id="ws" min="0.1" max="10" step="0.1" value="' + row.distance_station_km + '">' +
    '<label>Building age <b id="wy-v"></b></label><input type="range" id="wy" min="0" max="40" step="0.5" value="' + row.building_age_years + '">' +
    '<label>Finish quality</label><div class="seg" id="wg"><button data-g="C">Grade C</button><button data-g="B">Grade B</button><button data-g="A">Grade A</button></div>' +
    '<div class="sw' + (row.recently_renovated ? ' on' : '') + '" id="wr"><i></i>Fully renovated before sale</div>';
  function paint(){
    $('wa-v').textContent = Math.round(w.floor_area_sqm) + ' m²';
    $('ws-v').textContent = (+w.distance_station_km).toFixed(1) + ' km';
    $('wy-v').textContent = (+w.building_age_years).toFixed(1) + ' yrs';
    $('wg').querySelectorAll('button').forEach(function(b){ b.classList.toggle('on', b.dataset.g == w.quality_grade); });
    $('wr').classList.toggle('on', !!w.recently_renovated);
    var e = estimate(w), v = verdict(ask, e), d = e.value - e0.value;
    $('wo').innerHTML = '<div class="eyebrow">Scenario value</div><div class="huge" style="font-size:54px">' + bm(e.value) + '</div>' +
      '<div class="txt" style="font-size:16px;font-weight:800;color:' + (d >= 0 ? 'var(--green)' : 'var(--red)') + '">' + (d >= 0 ? '+' : '−') + bt(Math.abs(d)) + ' (' + sgn(d / e0.value) + ') vs today</div>' +
      '<div class="txt" style="margin:8px 0 14px">Likely range <b>' + bm(e.lo80) + ' – ' + bm(e.hi80) + '</b></div>' +
      '<div class="txt" style="font-size:12px;margin-bottom:6px;font-weight:700;color:var(--muted)">THE SAME ASKING PRICE WOULD BE</div><span class="pill ' + v.c + '"><i></i>' + v.t + '</span>';
  }
  $('wa').addEventListener('input', function(){ w.floor_area_sqm = +this.value; paint(); });
  $('ws').addEventListener('input', function(){ w.distance_station_km = +this.value; paint(); });
  $('wy').addEventListener('input', function(){ w.building_age_years = +this.value; paint(); });
  $('wg').querySelectorAll('button').forEach(function(b){ b.addEventListener('click', function(){ w.quality_grade = b.dataset.g; paint(); }); });
  $('wr').addEventListener('click', function(){ w.recently_renovated = w.recently_renovated ? 0 : 1; paint(); });
  paint();
}

function openOwn(){
  setNav('own');
  openSheet('<div><div class="eyebrow">Independent valuation</div><div class="st">Value any home</div></div>');
  var p = window._own || {row: Object.assign({}, D.homes[1].row), ask: 5200000, title: 'My home'};
  var r = p.row;
  function opt(list, v){ return list.map(function(x){ return '<option' + (x == v ? ' selected' : '') + '>' + x + '</option>'; }).join(''); }
  function inp(id, lab, v, step, cls){ return '<div class="f ' + (cls || '') + '"><label>' + lab + '</label><input id="' + id + '" type="number" step="' + (step || 'any') + '" value="' + v + '"></div>'; }
  $('sheetbody').innerHTML = '<div class="card fade-up"><div class="txt" style="margin-bottom:18px">Enter the home and its asking price. The estimate, range and verdict appear instantly.</div><div class="form">' +
    '<div class="f full"><label>Name for this home</label><input id="o_title" value="' + p.title + '"></div>' + inp('o_ask', 'Asking price (฿)', p.ask, 50000, 'full') +
    '<div class="f"><label>Property type</label><select id="o_type">' + opt(D.types, r.property_type) + '</select></div>' +
    '<div class="f"><label>District</label><select id="o_dist">' + opt(D.districts, r.district) + '</select></div>' +
    '<div class="f"><label>Finish quality</label><select id="o_grade">' + opt(['A', 'B', 'C'], r.quality_grade) + '</select></div>' +
    '<div class="f"><label>Recently renovated</label><select id="o_reno">' + opt(['No', 'Yes'], r.recently_renovated ? 'Yes' : 'No') + '</select></div>' +
    inp('o_area', 'Living area (m²)', r.floor_area_sqm) + inp('o_land', 'Land area (m², 0 for condo)', r.land_area_sqm) +
    inp('o_bed', 'Bedrooms', r.bedrooms, 1) + inp('o_bath', 'Bathrooms', r.bathrooms, 1) +
    inp('o_age', 'Building age (years)', r.building_age_years) + inp('o_floor', 'Floor level (condo)', r.floor_level, 1) +
    inp('o_park', 'Parking spaces', r.parking_spaces, 1) + inp('o_station', 'Distance to station (km)', r.distance_station_km) +
    inp('o_cbd', 'Distance to CBD (km)', r.distance_cbd_km) + inp('o_parkd', 'Distance to park (km)', r.distance_park_km) +
    inp('o_school', 'School quality (1–10)', r.school_quality_score) + inp('o_flood', 'Flood risk (0–100)', r.flood_risk_score) +
    inp('o_noise', 'Road noise (dB)', r.road_noise_db) +
    '</div><button class="bigbtn" id="o_go" style="margin-top:22px;max-width:320px">Check this price ◆</button></div>';
  $('o_go').addEventListener('click', function(){
    function n(id){ return +$(id).value; }
    var t = $('o_type').value;
    var row = {valuation_date: D.today, property_type: t, district: $('o_dist').value, floor_area_sqm: Math.max(15, n('o_area')),
      land_area_sqm: t == 'Condominium' ? 0 : n('o_land'), bedrooms: n('o_bed'), bathrooms: n('o_bath'), building_age_years: n('o_age'),
      quality_grade: $('o_grade').value, recently_renovated: $('o_reno').value == 'Yes' ? 1 : 0, floor_level: t == 'Condominium' ? n('o_floor') : 0,
      parking_spaces: n('o_park'), distance_cbd_km: n('o_cbd'), distance_station_km: n('o_station'), distance_park_km: n('o_parkd'),
      school_quality_score: n('o_school'), flood_risk_score: n('o_flood'), road_noise_db: n('o_noise')};
    window._own = {row: row, ask: n('o_ask'), title: $('o_title').value || 'My home'};
    setNav('own');
    openSheet('<div><div class="eyebrow">Price check · ' + row.property_type + ' · ' + row.district + '</div><div class="st">' + window._own.title + '</div></div><button class="ghost" id="o_edit" style="width:auto;margin-left:auto">Edit details</button>');
    $('o_edit').addEventListener('click', openOwn);
    renderCheck(window._own.title, row, window._own.ask);
  });
}

function openModel(){
  setNav('model');
  var s = D.summary;
  openSheet('<div><div class="eyebrow">Under the hood</div><div class="st">Our valuation model</div></div>');
  var rows = '', mx = 0;
  D.types.forEach(function(t){ mx = Math.max(mx, D.rel[t].med, D.rel[t].cmp_med); });
  D.types.forEach(function(t){ var r = D.rel[t];
    rows += '<div class="drv" style="grid-template-columns:150px 1fr 140px"><div class="dn">' + t + '</div><div><div style="height:12px;border-radius:8px;background:#CBD2DC;width:' + (r.cmp_med / mx * 100) + '%"></div><div style="height:12px;border-radius:8px;background:var(--gold);width:' + (r.med / mx * 100) + '%;margin-top:5px"></div></div><div class="dv"><span style="color:#64748B">' + pct(r.cmp_med) + '</span> → <span style="color:var(--gold2)">' + pct(r.med) + '</span></div></div>'; });
  $('sheetbody').innerHTML = '<div class="grid2" style="grid-template-columns:repeat(4,1fr)">' +
    [[bm(s.lr_mae), 'Average error'], [s.lr_r2.toFixed(3), 'R² on unseen sales'], [pct(s.lr_w10, 0), 'Within ±10%'], ['−' + pct(1 - s.lr_mae / s.cmp_mae, 0), 'Error vs comparables']].map(function(k){
      return '<div class="card fade-up"><div class="mid" style="font-size:34px">' + k[0] + '</div><div class="eyebrow" style="color:var(--muted)">' + k[1] + '</div></div>'; }).join('') + '</div>' +
    '<div class="grid2" style="margin-top:18px"><div class="card"><div class="eyebrow">Method</div><div class="serif" style="font-size:24px;margin:4px 0 8px">Log-price regression with market features</div>' +
    '<div class="kv"><span>Data</span><b>' + s.n_all.toLocaleString('en-US') + ' sales · 6 districts · 3 types</b></div><div class="kv"><span>Validation</span><b>80 / 20 split · ' + s.n_val + ' unseen sales</b></div>' +
    '<div class="kv"><span>Cleaning</span><b>Impossible values → median by type</b></div><div class="kv"><span>Leakage removed</span><b>Transfer fee (≈2% of price)</b></div>' +
    '<div class="kv"><span>Key features</span><b>Size, station access, age, schools, flood</b></div><div class="kv" style="border:none"><span>Price range</span><b>From test-sale errors, by type</b></div></div>' +
    '<div class="card"><div class="eyebrow">Typical error by property type</div><div class="legend" style="margin:8px 0 10px"><span><i style="background:#CBD2DC"></i>Comparable sales</span><span><i style="background:var(--gold)"></i>SilaValue model</span></div>' + rows + '</div></div>';
}

function certificate(title, row, ask, e, v, dr){
  var cc = {green:'#15803D', amber:'#B45309', red:'#BE123C'}[v.c];
  var top = dr.parts.slice().sort(function(a, b){ return Math.abs(b[1]) - Math.abs(a[1]); }).slice(0, 3);
  var drv = top.map(function(p){ return '<tr><td>' + p[0] + '</td><td style="text-align:right">' + sgn(Math.exp(p[1]) - 1) + '</td></tr>'; }).join('');
  var ref = 'SV-' + D.today.replace(/-/g, '') + '-' + (title.length * 97 % 10000);
  var dt = new Date(D.today).toLocaleDateString('en-GB', {day:'numeric', month:'long', year:'numeric'});
  var w = window.open('', '_blank');
  var h = '<!DOCTYPE html><html><head><meta charset="utf-8"><title>' + ref + ' · SilaValue</title><link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Manrope:wght@400;600;800&display=swap" rel="stylesheet">' +
  '<style>@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;font-family:Manrope,sans-serif;color:#14213D;background:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact}' +
  '.pg{width:210mm;min-height:297mm;padding:18mm;position:relative}.top{display:flex;justify-content:space-between;border-bottom:2px solid #C98A2B;padding-bottom:12px}' +
  '.logo{font-family:"DM Serif Display",serif;font-size:24px;letter-spacing:6px}.logo b{color:#C98A2B;font-weight:400}.sub{font-size:9px;letter-spacing:2px;color:#6B7280;text-transform:uppercase;font-weight:800}' +
  '.ref{text-align:right;font-size:10px;color:#6B7280;line-height:1.8;font-weight:600}.e{font-size:9.5px;letter-spacing:2.4px;text-transform:uppercase;color:#B06F12;font-weight:800;margin-top:26px}' +
  'h1{font-family:"DM Serif Display",serif;font-weight:400;font-size:38px;margin:6px 0 2px}.m{color:#4B5563;font-size:12.5px;line-height:1.7}' +
  '.val{display:grid;grid-template-columns:1.2fr 1fr;border-radius:14px;overflow:hidden;margin-top:22px;background:#FBF7EF}.val>div{padding:20px 22px}.val>div+div{background:#FFF;border:1px solid #EEE6D6;border-radius:0 14px 14px 0}' +
  '.big{font-weight:800;letter-spacing:-1px;font-size:40px;margin:6px 0}.pill{display:inline-block;padding:6px 12px;border-radius:30px;font-size:10px;font-weight:800;letter-spacing:1px;text-transform:uppercase;border:1.5px solid}' +
  'table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px}td{padding:9px 0;border-bottom:1px solid #EEE6D6}td:first-child{color:#6B7280}' +
  '.two{display:grid;grid-template-columns:1fr 1fr;gap:26px}.sig{margin-top:40px;display:flex;justify-content:space-between;font-size:10px;color:#6B7280}.sig div{width:42%;border-top:1px solid #14213D;padding-top:6px}' +
  '.foot{position:absolute;left:18mm;right:18mm;bottom:14mm;border-top:1px solid #EEE6D6;padding-top:10px;font-size:9px;color:#6B7280;line-height:1.7}</style></head><body><div class="pg">' +
  '<div class="top"><div><div class="logo">SILA<b>◆</b>VALUE</div><div class="sub">Private Residences · Nakhon Sila</div></div><div class="ref">VALUATION CERTIFICATE<br>Ref ' + ref + '<br>' + dt + '</div></div>' +
  '<div class="e">' + row.property_type + ' · ' + row.district + '</div><h1>' + title + '</h1><div class="m">' + specLine(row) + ' · Grade ' + row.quality_grade + ' · ' + Math.round(row.building_age_years) + ' years old</div>' +
  '<div class="val"><div><div class="e" style="margin:0">Estimated market value</div><div class="big">' + bt(e.value) + '</div><div class="m">Likely range (80%): <b>' + bt(e.lo80) + ' – ' + bt(e.hi80) + '</b></div></div>' +
  '<div><div class="e" style="margin:0">Asking price</div><div class="big" style="font-size:30px">' + bt(ask) + '</div><span class="pill" style="color:' + cc + ';border-color:' + cc + '">' + v.t + '</span></div></div>' +
  '<p class="m" style="margin-top:16px">' + v.s + '</p>' +
  '<div class="two"><div><div class="e">Main price drivers</div><table>' + drv + '</table></div><div><div class="e">Basis of valuation</div><table>' +
  '<tr><td>Method</td><td style="text-align:right">Log-price regression</td></tr><tr><td>Evidence</td><td style="text-align:right">' + D.summary.n_all.toLocaleString('en-US') + ' Nakhon Sila sales</td></tr>' +
  '<tr><td>Cross-check</td><td style="text-align:right">Comparable-sales median</td></tr><tr><td>Range</td><td style="text-align:right">Errors on unseen sales</td></tr></table></div></div>' +
  '<div class="sig"><div>Valuer · SilaValue Analytics</div><div>Client acknowledgement</div></div>' +
  '<div class="foot">This certificate is an automated estimate for discussion, not a formal appraisal. Fictional demonstration for EC113066 · Khon Kaen University.</div>' +
  '</div><script>setTimeout(function(){window.print()},900)<\/script></body></html>';
  w.document.open(); w.document.write(h); w.document.close();
}

vp.addEventListener('wheel', function(e){
  if($('sheet').classList.contains('on')) return;
  e.preventDefault(); zoomAt(e.clientX, e.clientY, sc * Math.exp(-e.deltaY * 0.0015), false); $('hint').style.opacity = 0;
}, {passive:false});
var pts = {}, last = null, pinch = null;
vp.addEventListener('pointerdown', function(e){
  vp.setPointerCapture(e.pointerId); pts[e.pointerId] = {x:e.clientX, y:e.clientY}; vp.classList.add('drag'); last = {x:e.clientX, y:e.clientY};
  var k = Object.keys(pts); if(k.length == 2){ var a = pts[k[0]], b = pts[k[1]]; pinch = {d:Math.hypot(a.x - b.x, a.y - b.y), s:sc}; }
});
vp.addEventListener('pointermove', function(e){
  if(!pts[e.pointerId]) return; pts[e.pointerId] = {x:e.clientX, y:e.clientY};
  var k = Object.keys(pts);
  if(k.length == 2 && pinch){ var a = pts[k[0]], b = pts[k[1]]; zoomAt((a.x + b.x) / 2, (a.y + b.y) / 2, pinch.s * Math.hypot(a.x - b.x, a.y - b.y) / pinch.d, false); }
  else if(last && sc > 1){ tx += e.clientX - last.x; ty += e.clientY - last.y; clampCam(); applyCam(false); }
  last = {x:e.clientX, y:e.clientY};
});
function up(e){ delete pts[e.pointerId]; if(Object.keys(pts).length < 2) pinch = null; if(!Object.keys(pts).length){ vp.classList.remove('drag'); last = null; } }
vp.addEventListener('pointerup', up); vp.addEventListener('pointercancel', up);
vp.addEventListener('dblclick', function(e){ if(sc > 1.05) resetCam(true); else zoomAt(e.clientX, e.clientY, 2.2, true); });
$('zin').addEventListener('click', function(){ zoomAt(innerWidth / 2, innerHeight / 2, sc * 1.5, true); });
$('zout').addEventListener('click', function(){ zoomAt(innerWidth / 2, innerHeight / 2, sc / 1.5, true); });
$('zreset').addEventListener('click', function(){ resetCam(true); });
document.addEventListener('keydown', function(e){
  if(e.key == 'Escape'){ if($('sheet').classList.contains('on')) closeSheet(); else if(mode == 'room') openPlan(); else if(mode == 'plan') openExt(); else goCity(); }
  if(!home || $('sheet').classList.contains('on')) return;
  if(mode == 'room' && e.key == 'ArrowRight') openRoom((roomIdx + 1) % home.rooms.length);
  if(mode == 'room' && e.key == 'ArrowLeft') openRoom((roomIdx - 1 + home.rooms.length) % home.rooms.length);
});
window.addEventListener('resize', function(){ clampCam(); applyCam(false); fitIntro(); });
$('logo').addEventListener('click', function(){ closeSheet(); goCity(); });
$('nav-res').addEventListener('click', function(){ closeSheet(); goCity(); });
$('nav-own').addEventListener('click', openOwn);
$('nav-model').addEventListener('click', openModel);

renderIntro();
cur = 'city'; S.city.classList.add('on');
setTimeout(fitIntro, 300);
var all = Array.prototype.slice.call(document.querySelectorAll('#cam img')), loaded = 0;
function tick(){ loaded++; $('lbar').style.width = (loaded / all.length * 100) + '%'; if(loaded >= all.length) finish(); }
var finished = false;
function finish(){ if(finished) return; finished = true; $('loader').style.opacity = 0; setTimeout(function(){ $('loader').style.display = 'none'; }, 900); }
all.forEach(function(im){ if(im.complete) tick(); else { im.addEventListener('load', tick); im.addEventListener('error', tick); } });
setTimeout(finish, 9000);
setTimeout(function(){ $('hint').style.opacity = 0; }, 8000);
</script></body></html>
"""

def html_box(code, h):
    if hasattr(st, "iframe"):
        st.iframe(code, height=h)
    else:
        components.html(code, height=h)


serving = False
try:
    serving = bool(st.get_option("server.enableStaticServing"))
except Exception:
    serving = False

page = build_page("static" if serving else "data")

try:
    backup = build_page("file")
    with open(os.path.join(folder, "SilaValue_Experience.html"), "w", encoding="utf-8") as f:
        f.write(backup)
except Exception:
    pass

st.markdown("""
<style>
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer,
[data-testid="stSidebarCollapsedControl"], [data-testid="stStatusWidget"] { display:none !important; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { overflow:hidden !important; background:#0E1626 !important; }
.block-container, [data-testid="stMainBlockContainer"] { padding:0 !important; max-width:100% !important; }
[data-testid="stVerticalBlock"] { gap:0 !important; }
[data-testid="stElementContainer"]:has(style) { display:none; }
iframe { position:fixed; inset:0; width:100vw !important; height:100vh !important; border:none; z-index:10; }
</style>
""", unsafe_allow_html=True)

html_box(page, 900)
