"""
app.py  –  House Price Prediction System (Random Forest)
==========================================================
Single-file Streamlit application.
Run:  streamlit run app.py

Submission checklist (per project guidelines):
  [x] Complete source code  ->  app.py
  [x] Dataset               ->  House_Price.csv
  [x] Requirements file     ->  requirements.txt
  [x] AI/ML technique       ->  Random Forest Regressor (Ensemble ML)

Install:  pip install streamlit scikit-learn pandas numpy plotly
"""

import re, os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="House Price Prediction | Random Forest",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
CSV_PATH     = "House_Price.csv"
CAT_COLS     = ["HOUSE_TYPE", "Area_Type", "Location"]
NUM_COLS     = ["BHK_num", "Sqft_num", "Ppsf_num"]
FEATURE_COLS = CAT_COLS + NUM_COLS
FEAT_LABELS  = ["House Type", "Area Type", "Location", "BHK", "Area (sqft)", "Price/sqft"]
TARGET       = "Price_L"

# ─────────────────────────────────────────────────────────────────────────────
# DATA PARSING HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def parse_price(val):
    if pd.isna(val): return None
    val = re.sub(r"[₹,]", "", str(val)).strip()
    m = re.match(r"([\d.]+)\s*([A-Za-z]*)", val)
    if not m: return None
    num, unit = float(m.group(1)), m.group(2).upper()
    if unit == "CR":  return num * 100
    if unit == "L":   return num
    if unit == "K":   return num / 100
    return num

def parse_num(val, pattern=r"([\d.]+)"):
    if pd.isna(val): return None
    m = re.search(pattern, str(val).replace(",", ""))
    return float(m.group(1)) if m else None

def fmt(lakhs):
    if lakhs >= 100: return f"Rs. {lakhs/100:.2f} Cr"
    return f"Rs. {lakhs:.2f} L"

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    df = pd.read_csv(CSV_PATH)
    df["Price_L"]  = df["Flat_Price"].apply(parse_price)
    df["BHK_num"]  = df["BHK"].apply(lambda v: parse_num(v, r"(\d+)"))
    df["Sqft_num"] = df["Total_Sq.ft"].apply(parse_num)
    df["Ppsf_num"] = df["Price_per_sq.ft"].apply(parse_num)
    df_clean = df[CAT_COLS + NUM_COLS + [TARGET]].dropna()
    df_clean = df_clean[df_clean[TARGET] > 0].copy()
    return df_clean

# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING  (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training Random Forest model (first run only)...")
def train_model():
    df = load_data()

    encoders = {}
    df_enc = df.copy()
    for col in CAT_COLS:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        encoders[col] = le

    X = df_enc[FEATURE_COLS].values.astype(float)
    y = df_enc[TARGET].values.astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred   = rf.predict(X_test)
    mae      = mean_absolute_error(y_test, y_pred)
    rmse     = mean_squared_error(y_test, y_pred) ** 0.5
    r2       = r2_score(y_test, y_pred)

    # Feature importances
    importances = rf.feature_importances_

    # Tree depth info
    depths = [est.get_depth() for est in rf.estimators_[:20]]

    unique_vals = {col: sorted(encoders[col].classes_.tolist()) for col in CAT_COLS}

    return {
        "model":        rf,
        "encoders":     encoders,
        "unique_vals":  unique_vals,
        "mae":          mae,
        "rmse":         rmse,
        "r2":           r2,
        "n_samples":    len(df),
        "importances":  importances,
        "tree_depths":  depths,
        "y_actual":     y_test,
        "y_pred":       y_pred,
        "X_test":       X_test,
    }

# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
def predict_price(bundle, house_type, area_type, location, bhk, sqft, ppsf):
    vals_map = {"HOUSE_TYPE": house_type, "Area_Type": area_type, "Location": location}
    row = []
    for col in CAT_COLS:
        le  = bundle["encoders"][col]
        val = vals_map[col]
        row.append(le.transform([val])[0] if val in le.classes_ else 0)
    row += [float(bhk), float(sqft), float(ppsf)]
    X = np.array([row], dtype=float)
    return float(bundle["model"].predict(X)[0])

# ─────────────────────────────────────────────────────────────────────────────
# GUARD
# ─────────────────────────────────────────────────────────────────────────────
if not os.path.exists(CSV_PATH):
    st.error(f"Dataset **{CSV_PATH}** not found. Place it in the same folder as app.py.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA & TRAIN
# ─────────────────────────────────────────────────────────────────────────────
df     = load_data()
bundle = train_model()

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title("🏠 House Price Predictor")
st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**Technique:** Machine Learning  
**Algorithm:** Random Forest Regressor  
**Trees:** 200 estimators  
**Max Depth:** 20  
**Max Features:** sqrt  
**Dataset:** Kolkata Housing Listings  
""")
st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**Dataset Stats**
- Total records: **{bundle['n_samples']:,}**
- Features used: **{len(FEATURE_COLS)}**
- Locations: **{len(bundle['unique_vals']['Location'])}**
- House types: **{len(bundle['unique_vals']['HOUSE_TYPE'])}**
""")
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Workflow**
1. Load & parse CSV
2. Label-encode categories
3. Split train/test (80/20)
4. Train Random Forest (200 trees)
5. Predict on new inputs
""")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN TITLE
# ─────────────────────────────────────────────────────────────────────────────
st.title("🏠 House Price Prediction System")
st.markdown(
    "**ML Project** · Random Forest Regressor · "
    "Scikit-learn · Streamlit UI · Kolkata Housing Dataset"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("R² Score",        f"{bundle['r2']:.4f}",         help="Coefficient of determination (1.0 = perfect)")
k2.metric("MAE",             f"Rs. {bundle['mae']:.1f} L",  help="Mean Absolute Error in Lakhs")
k3.metric("RMSE",            f"Rs. {bundle['rmse']:.1f} L", help="Root Mean Squared Error in Lakhs")
k4.metric("Training Samples", f"{int(bundle['n_samples']*0.8):,}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Project Overview",
    "📊 Data Exploration",
    "🌲 Model Analysis",
    "🔮 Predict Price",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 – PROJECT OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Project Overview")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("""
### Objective
Build a Machine Learning system to predict the **selling price of residential
properties** in Kolkata using a Random Forest Regressor.

### Problem Statement
Real estate prices depend on many factors — location, size, property type, etc.
Manual price estimation is unreliable. This system uses a trained Random Forest
model to provide an instant, data-driven price estimate.

### ML Technique Used
- **Random Forest Regressor** — ensemble of 200 decision trees
- Each tree is trained on a random subset of data (bagging)
- Final prediction = average of all tree predictions
- Naturally handles non-linear relationships and outliers
        """)

    with c2:
        st.markdown("""
### Dataset
| Property | Value |
|---|---|
| Source | Kolkata Housing Listings |
| Total Records | 3,969 |
| Usable Records | 3,966 |
| File | House_Price.csv |

### Features Used
| Feature | Type |
|---|---|
| House Type | Categorical |
| Area Type | Categorical |
| Location | Categorical |
| BHK (Bedrooms) | Numeric |
| Total Area (sq.ft) | Numeric |
| Price per sq.ft | Numeric |

### Target Variable
Flat Price (in **Lakhs**)
        """)

    st.markdown("---")

    st.markdown("""
### How Random Forest Works
```
Training Data
      |
      +---> Tree 1 (random subset) ---> Prediction 1
      |
      +---> Tree 2 (random subset) ---> Prediction 2
      |
      +---> Tree 3 (random subset) ---> Prediction 3
      |
     ...          (200 trees total)
      |
      +---> Average of all predictions = Final Price
```
    """)

    st.markdown("### Dataset Preview")
    raw = pd.read_csv(CSV_PATH)
    st.dataframe(raw.head(10), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 – DATA EXPLORATION
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Exploratory Data Analysis")

    # Row 1: Price distribution + BHK count
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        cap_df = df[df["Price_L"] <= df["Price_L"].quantile(0.98)]
        fig = px.histogram(
            cap_df, x="Price_L", nbins=60,
            title="Distribution of House Prices (Lakhs)",
            labels={"Price_L": "Price (Lakhs)"},
            color_discrete_sequence=["#3b82f6"],
        )
        fig.update_layout(bargap=0.05, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with r1c2:
        bhk_counts = df["BHK_num"].value_counts().sort_index().reset_index()
        bhk_counts.columns = ["BHK", "Count"]
        fig = px.bar(
            bhk_counts, x="BHK", y="Count",
            title="Number of Properties by BHK",
            color="Count", color_continuous_scale="Blues",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Row 2: Median price by BHK + Area vs Price scatter
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        bhk_price = (
            df.groupby("BHK_num")["Price_L"].median().reset_index()
            .rename(columns={"BHK_num": "BHK", "Price_L": "Median Price (L)"})
        )
        fig = px.bar(
            bhk_price, x="BHK", y="Median Price (L)",
            title="Median Price by BHK",
            color="Median Price (L)", color_continuous_scale="Viridis",
        )
        st.plotly_chart(fig, use_container_width=True)

    with r2c2:
        samp = df[df["Price_L"] <= df["Price_L"].quantile(0.97)].sample(
            min(800, len(df)), random_state=1
        )
        fig = px.scatter(
            samp, x="Sqft_num", y="Price_L", color="BHK_num",
            title="Total Area vs Price",
            labels={"Sqft_num": "Area (sq.ft)", "Price_L": "Price (Lakhs)", "BHK_num": "BHK"},
            color_continuous_scale="Turbo", opacity=0.6,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Row 3: House type pie + Top locations
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        ht_counts = df["HOUSE_TYPE"].value_counts().reset_index()
        ht_counts.columns = ["House Type", "Count"]
        fig = px.pie(
            ht_counts, names="House Type", values="Count",
            title="Property Type Distribution",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(fig, use_container_width=True)

    with r3c2:
        top_loc = (
            df.groupby("Location")["Price_L"].median()
            .sort_values(ascending=False).head(15).reset_index()
        )
        top_loc.columns = ["Location", "Median Price (L)"]
        fig = px.bar(
            top_loc, x="Median Price (L)", y="Location",
            orientation="h",
            title="Top 15 Locations by Median Price",
            color="Median Price (L)", color_continuous_scale="Reds",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    # Row 4: Correlation heatmap
    st.markdown("### Feature Correlation Heatmap")
    corr   = df[NUM_COLS + [TARGET]].corr().round(3)
    labels = ["BHK", "Area (sq.ft)", "Price/sqft", "Price (L)"]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=labels, y=labels,
        colorscale="RdBu", zmid=0,
        text=corr.values.round(2), texttemplate="%{text}",
        textfont={"size": 13},
    ))
    fig.update_layout(title="Pearson Correlation between Numeric Features", height=380)
    st.plotly_chart(fig, use_container_width=True)

    # Descriptive stats
    st.markdown("### Descriptive Statistics")
    st.dataframe(
        df[NUM_COLS + [TARGET]]
        .rename(columns={"BHK_num": "BHK", "Sqft_num": "Area (sqft)",
                         "Ppsf_num": "Price/sqft (K)", "Price_L": "Price (L)"})
        .describe().round(2),
        use_container_width=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 – MODEL ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Random Forest Model Analysis")

    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("R² Score", f"{bundle['r2']:.4f}")
    mc2.metric("MAE",      f"Rs. {bundle['mae']:.2f} L")
    mc3.metric("RMSE",     f"Rs. {bundle['rmse']:.2f} L")
    mc4.metric("Trees",    "200")

    st.markdown("---")

    ma1, ma2 = st.columns(2)

    # Feature importance bar chart
    with ma1:
        fi_df = (
            pd.DataFrame({"Feature": FEAT_LABELS, "Importance": bundle["importances"]})
            .sort_values("Importance", ascending=True)
        )
        fig = px.bar(
            fi_df, x="Importance", y="Feature",
            orientation="h",
            title="Feature Importance (Random Forest)",
            color="Importance",
            color_continuous_scale="Greens",
            labels={"Importance": "Importance Score"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Actual vs Predicted scatter
    with ma2:
        cap   = np.percentile(bundle["y_actual"], 97)
        mask  = bundle["y_actual"] <= cap
        fig = px.scatter(
            x=bundle["y_actual"][mask],
            y=bundle["y_pred"][mask],
            labels={"x": "Actual Price (L)", "y": "Predicted Price (L)"},
            title="Actual vs Predicted Price",
            opacity=0.5,
            color_discrete_sequence=["#8b5cf6"],
        )
        mn, mx = float(bundle["y_actual"][mask].min()), float(bundle["y_actual"][mask].max())
        fig.add_trace(go.Scatter(
            x=[mn, mx], y=[mn, mx], mode="lines", name="Perfect Fit",
            line=dict(color="red", dash="dash", width=1.5),
        ))
        st.plotly_chart(fig, use_container_width=True)

    mb1, mb2 = st.columns(2)

    # Residuals histogram
    with mb1:
        residuals = bundle["y_actual"] - bundle["y_pred"]
        cap_res   = np.percentile(np.abs(residuals), 97)
        fig = px.histogram(
            x=residuals[np.abs(residuals) < cap_res],
            nbins=50,
            title="Residuals Distribution (Actual - Predicted)",
            labels={"x": "Residual (Lakhs)"},
            color_discrete_sequence=["#10b981"],
        )
        fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Zero error")
        st.plotly_chart(fig, use_container_width=True)

    # Tree depth distribution
    with mb2:
        fig = px.histogram(
            x=bundle["tree_depths"],
            nbins=15,
            title="Tree Depth Distribution (first 20 trees)",
            labels={"x": "Tree Depth"},
            color_discrete_sequence=["#f97316"],
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Model hyperparameters table
    st.markdown("### Model Hyperparameters")
    hp = {
        "Parameter":   ["n_estimators", "max_depth", "min_samples_split",
                        "min_samples_leaf", "max_features", "random_state"],
        "Value":       ["200", "20", "4", "2", "sqrt", "42"],
        "Description": [
            "Number of decision trees in the forest",
            "Maximum depth of each tree",
            "Minimum samples to split an internal node",
            "Minimum samples required at a leaf node",
            "Number of features at each split (sqrt of total)",
            "Seed for reproducibility",
        ],
    }
    st.dataframe(pd.DataFrame(hp), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 – PREDICT
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Predict House Price")
    st.markdown("Fill in the property details below and click **Predict**.")

    p1, p2 = st.columns(2, gap="large")

    with p1:
        st.markdown("#### Property Characteristics")
        house_type = st.selectbox("House Type",  options=bundle["unique_vals"]["HOUSE_TYPE"])
        area_type  = st.selectbox("Area Type",   options=bundle["unique_vals"]["Area_Type"])
        location   = st.selectbox("Location",    options=bundle["unique_vals"]["Location"])

    with p2:
        st.markdown("#### Size & Pricing")
        bhk  = st.slider("BHK (Bedrooms)", min_value=1, max_value=15, value=3)
        sqft = st.number_input("Total Area (sq.ft)", min_value=200, max_value=50000,
                               value=1200, step=50)
        ppsf = st.number_input(
            "Price per sq.ft (K/sq.ft)", min_value=0.5, max_value=200.0,
            value=5.0, step=0.5, format="%.2f",
            help="e.g. 5.0 means Rs. 5,000 per sq.ft",
        )

    st.divider()

    if st.button("Predict House Price", type="primary", use_container_width=True):
        price = predict_price(bundle, house_type, area_type, location, bhk, sqft, ppsf)
        low, high = price * 0.90, price * 1.10

        st.success("Prediction complete!")

        pr1, pr2, pr3 = st.columns(3)
        pr1.metric("Estimated Price",    fmt(price))
        pr2.metric("Lower Bound (-10%)", fmt(low))
        pr3.metric("Upper Bound (+10%)", fmt(high))

        st.markdown("---")
        ch1, ch2 = st.columns(2)

        # Gauge chart
        with ch1:
            max_gauge = max(price * 2, 500)
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=price,
                title={"text": "Predicted Price (Lakhs)"},
                gauge={
                    "axis": {"range": [0, max_gauge]},
                    "bar":  {"color": "#3b82f6"},
                    "steps": [
                        {"range": [0,                  max_gauge*0.33], "color": "#d1fae5"},
                        {"range": [max_gauge*0.33, max_gauge*0.67], "color": "#fef3c7"},
                        {"range": [max_gauge*0.67, max_gauge],       "color": "#fee2e2"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 3},
                        "thickness": 0.75,
                        "value": price,
                    },
                },
                number={"suffix": " L", "font": {"size": 28}},
            ))
            fig.update_layout(height=320)
            st.plotly_chart(fig, use_container_width=True)

        # Price range bar chart
        with ch2:
            fig = go.Figure(go.Bar(
                x=["Lower (-10%)", "Predicted", "Upper (+10%)"],
                y=[low, price, high],
                marker_color=["#86efac", "#3b82f6", "#fca5a5"],
                text=[fmt(low), fmt(price), fmt(high)],
                textposition="outside",
            ))
            fig.update_layout(
                title="Price Range Estimate",
                yaxis_title="Price (Lakhs)",
                showlegend=False,
                height=320,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Comparison with dataset medians
        st.markdown("#### How does this compare?")
        bhk_med     = df[df["BHK_num"] == bhk]["Price_L"].median()
        overall_med = df["Price_L"].median()

        fig = go.Figure(go.Bar(
            x=["Your Property", f"Median ({int(bhk)} BHK)", "Overall Median"],
            y=[price, bhk_med, overall_med],
            marker_color=["#3b82f6", "#a78bfa", "#6ee7b7"],
            text=[fmt(price), fmt(bhk_med), fmt(overall_med)],
            textposition="outside",
        ))
        fig.update_layout(
            title="Your Prediction vs Dataset Medians",
            yaxis_title="Price (Lakhs)",
            showlegend=False,
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Input summary
        with st.expander("Input Summary"):
            summ = {
                "House Type":      house_type,
                "Area Type":       area_type,
                "Location":        location,
                "BHK":             f"{bhk} BHK",
                "Total Area":      f"{sqft} sq.ft",
                "Price / sq.ft":   f"Rs. {ppsf} K/sq.ft",
                "Predicted Price": fmt(price),
                "Price Range":     f"{fmt(low)}  to  {fmt(high)}",
            }
            for k, v in summ.items():
                st.markdown(f"**{k}:** {v}")

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:gray;font-size:13px;'>"
    "House Price Prediction System &nbsp;|&nbsp; Random Forest Regressor &nbsp;|&nbsp; "
    "Kolkata Housing Dataset &nbsp;|&nbsp; Built with Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
