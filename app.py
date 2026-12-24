import base64
import json
import pickle
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Car price estimator", page_icon="🚗", layout="centered")


@st.cache_resource
def load_artifacts():
    with open("preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    model = keras.models.load_model("model.keras", compile=False)
    with open("target_transform.json") as f:
        transform = json.load(f)
    return preprocessor, model, transform


@st.cache_data
def load_cars():
    return pd.read_csv("car_MSRP.csv").drop_duplicates()


def predict(row):
    X = preprocessor.transform(pd.DataFrame([row])[list(preprocessor.feature_names_in_)])
    X = X.toarray() if hasattr(X, "toarray") else X
    y = float(model.predict(X, verbose=0)[0, 0])
    return float(np.expm1(y)) if transform["inverse_transformation"] == "expm1" else y


CAR_SVG = '''<svg class="car" viewBox="0 0 420 150">
<defs>
<linearGradient id="paint" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ff6b6b"/><stop offset=".35" stop-color="#d1121f"/><stop offset=".55" stop-color="#f0404a"/><stop offset=".62" stop-color="#b10d19"/><stop offset="1" stop-color="#4a050a"/></linearGradient>
<linearGradient id="glass" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#cfe6f5"/><stop offset=".45" stop-color="#31495e"/><stop offset="1" stop-color="#0e1822"/></linearGradient>
<linearGradient id="rim" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset=".5" stop-color="#9aa0a8"/><stop offset="1" stop-color="#e4e7eb"/></linearGradient>
</defs>
<ellipse cx="212" cy="143" rx="200" ry="6" fill="#000" opacity=".45"/>
<g class="body">
<path d="M14 112C10 96 13 82 24 76L48 70C70 66 90 64 108 62C140 36 168 22 214 21C260 20 290 34 320 58C356 62 388 70 401 82C410 90 411 106 405 116L372 121C372 76 296 76 296 121H138C138 76 62 76 62 121L22 119Z" fill="url(#paint)"/>
<path d="M122 61C148 39 174 29 208 28L210 59ZM219 28C254 28 278 39 302 58L221 59Z" fill="url(#glass)" stroke="#16161a" stroke-width="3" stroke-linejoin="round"/>
<path d="M26 82C110 68 290 68 398 86" fill="none" stroke="#ff9b9b" stroke-width="1.5" opacity=".8"/>
<path d="M140 112H294" stroke="#22060a" stroke-width="7"/>
<path d="M214 62V106M121 64Q112 85 134 104M305 62Q308 85 294 104" fill="none" stroke="#6b0710" stroke-width="1.2"/>
<path d="M188 72h16M278 72h16" stroke="#e8e8ec" stroke-width="3" stroke-linecap="round"/>
<path d="M298 56q14-6 18 4l-16 3z" fill="#a50c17"/>
<path d="M372 76q20 3 30 12l-24-2z" fill="#fff6c9"/>
<path d="M17 82l24-6-2 9-23 4z" fill="#ff3b30" stroke="#5c0008"/>
<path d="M388 102h19l-3 10h-18z" fill="#17171a"/>
</g>
<g transform="translate(100 118)"><circle r="27" fill="#0c0c0e"/><circle r="23" fill="none" stroke="#2a2a2e" stroke-width="2"/>
    <circle r="19" fill="#25272c" stroke="url(#rim)" stroke-width="3"/>
    <g class="wheel" fill="url(#rim)"><circle r="17" fill="none"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(0)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(72)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(144)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(216)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(288)"/><circle r="6"/><circle r="2" fill="#333"/></g></g><g transform="translate(334 118)"><circle r="27" fill="#0c0c0e"/><circle r="23" fill="none" stroke="#2a2a2e" stroke-width="2"/>
    <circle r="19" fill="#25272c" stroke="url(#rim)" stroke-width="3"/>
    <g class="wheel" fill="url(#rim)"><circle r="17" fill="none"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(0)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(72)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(144)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(216)"/><path d="M-2.2-5L-3.2-16H3.2L2.2-5z" transform="rotate(288)"/><circle r="6"/><circle r="2" fill="#333"/></g></g>
</svg>'''

SCENE = """
<style>
body{margin:0;font-family:'Trebuchet MS',sans-serif;color:#fff}
.sky{position:relative;height:310px;overflow:hidden;border-radius:18px;
     background:linear-gradient(#1d2b64,#5b5f97 60%,#f4a261)}
.road{position:absolute;bottom:0;width:100%;height:56px;background:#2b2d33}
.lane{position:absolute;top:26px;left:0;width:200%;height:5px;
      background:repeating-linear-gradient(90deg,#ffd166 0 36px,transparent 36px 72px);
      animation:road .5s linear infinite}
img.car{bottom:18px}
.car{position:absolute;bottom:12px;width:min(390px,92%);left:max(4%,calc(50% - 195px));
     animation:arrive 1.6s cubic-bezier(.2,.8,.2,1) both}
.body{animation:bob .35s ease-in-out infinite alternate}
.wheel{transform-box:fill-box;transform-origin:center;animation:spin .6s linear infinite}
.title{position:absolute;top:20px;width:100%;text-align:center;font-size:17px}
.inr{font-size:26px;color:#ffe08a}
.price{font-size:42px;font-weight:bold;margin-top:4px;font-variant-numeric:tabular-nums}
@keyframes road{to{transform:translateX(-72px)}}
@keyframes arrive{from{transform:translateX(-600px)}}
@keyframes bob{to{transform:translateY(1px)}}
@keyframes spin{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
</style>
<div class="sky">
  <div class="title">__TITLE__<div class="price" id="p">__START__</div><div class="inr" id="r"></div></div>
  <div class="road"><div class="lane"></div></div>
  __CAR__
</div>
<script>
const target = __VALUE__;
if (target) {
  const el = document.getElementById("p"), t0 = performance.now();
  const step = now => {
    const k = Math.min((now - t0) / 1600, 1);
    el.textContent = "$" + Math.round(target * (1 - Math.pow(1 - k, 3))).toLocaleString("en-US");
    document.getElementById("r").textContent = "₹" + Math.round(target * __RATE__ * (1 - Math.pow(1 - k, 3))).toLocaleString("en-IN");
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
</script>
"""


def inr(amount):
    # Indian grouping: 28,21,292
    digits = f"{amount:.0f}"
    head, tail = digits[:-3], digits[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return "₹" + ",".join(groups + [tail])


def car_art():
    # Put a transparent side-view photo named car.png (facing right) beside app.py to use it.
    if Path("car.png").exists():
        data = base64.b64encode(Path("car.png").read_bytes()).decode()
        return f'<img class="car" alt="Car" src="data:image/png;base64,{data}">'
    return CAR_SVG


def scene(title, value=None, rate=0):
    html = SCENE.replace("__CAR__", car_art()).replace("__RATE__", str(rate)).replace("__TITLE__", title).replace("__START__", "$0" if value else "")
    st.iframe(html.replace("__VALUE__", str(round(value)) if value else "null"), height=326)


preprocessor, model, transform = load_artifacts()
cars = load_cars()

st.title("Car price estimator")
hero = st.container()
rate = st.number_input("Rupees per US dollar", 50.0, 200.0, 92.35, 0.05,
                       help="Set to a recent rate. Update it whenever the rate changes.")

# Choose a real car first; its specs prefill the fields below.
c1, c2, c3 = st.columns(3)
make = c1.selectbox("Make", sorted(cars["Make"].unique()))
by_make = cars[cars["Make"] == make]
name = c2.selectbox("Model", sorted(by_make["Model"].astype(str).unique()))
by_model = by_make[by_make["Model"].astype(str) == name]
known = sorted(int(y) for y in by_model["Year"].unique())
years = list(range(2026, 1989, -1))
year = c3.selectbox("Year", years, index=years.index(known[-1]), key=f"year-{make}-{name}")
# If the data has no such car for this year, start from the closest year it has.
source_year = min(known, key=lambda y: abs(y - year))
versions = by_model[by_model["Year"] == source_year]
if year != source_year:
    st.warning(
        f"Your data has no {year} {make} {name}, so the specs come from the {source_year} one. "
        "Treat this estimate with extra caution, especially for years after 2017."
    )


def describe(i):
    r = versions.loc[i]
    hp = "" if pd.isna(r["Engine HP"]) else f", {r['Engine HP']:.0f} hp"
    return f"{r['Vehicle Style']}, {r['Transmission Type'].lower()}, {r['Driven_Wheels']}{hp}"


idx = st.selectbox("Version", versions.index, format_func=describe)
base = versions.loc[idx]
row = base.iloc[:-1].to_dict()  # everything except the price column
row["Year"] = year


def choose(col, label, box):
    options = sorted(cars[col].dropna().unique())
    current = options.index(base[col]) if pd.notna(base[col]) else None
    picked = box.selectbox(label, options, index=current, key=f"{col}-{idx}")
    row[col] = np.nan if picked is None else picked


def number(col, label, box, low, high):
    value = cars[col].median() if pd.isna(base[col]) else base[col]
    row[col] = box.number_input(label, low, high, int(value), key=f"{col}-{idx}")


with st.expander("Adjust specifications"):
    a, b = st.columns(2)
    number("Engine HP", "Horsepower", a, 50, 1100)
    number("Engine Cylinders", "Cylinders (0 for electric)", b, 0, 16)
    number("highway MPG", "Highway MPG", a, 5, 400)
    number("city mpg", "City MPG", b, 5, 200)
    number("Number of Doors", "Doors", a, 2, 4)
    choose("Engine Fuel Type", "Fuel", b)
    choose("Transmission Type", "Transmission", a)
    choose("Driven_Wheels", "Drive", b)
    choose("Vehicle Size", "Size", a)
    choose("Vehicle Style", "Body style", b)
    choose("Market Category", "Market category", st)

clicked = st.button("Estimate price", type="primary", width="stretch")

with hero:
    if clicked:
        with st.spinner("Estimating..."):
            price = predict(row)
        scene(f"Estimated price for your {year} {make} {name}", price, rate)
        listed = base.iloc[-1]
        st.caption(
            f"Listed MSRP of the {source_year} version you started from: ${listed:,.0f} ({inr(listed * rate)}). "
            "Rupee figures are a direct currency conversion, not Indian showroom prices. "
            "On held-out test cars, half of the estimates were within about 11% of MSRP."
        )
    else:
        scene("Pick a car below, then press Estimate price")