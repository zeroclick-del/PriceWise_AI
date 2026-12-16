"""PriceWise AI — demand forecasting and revenue-based price suggestion MVP."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import tensorflow as tf

from src.config import (
    RAW_DATA_PATH, MODELS_DIR, NUMERIC_FEATURES, CATEGORICAL_FEATURES
)
from src.data_validation import load_dataset
from src.preprocessing import add_calendar_features

st.set_page_config(page_title="PriceWise AI", page_icon="📈", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = MODELS_DIR / "demand_model.keras"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


@st.cache_data
def load_default_data():
    return load_dataset(RAW_DATA_PATH)


def predict_demand(input_df, model, preprocessor):
    """Apply the exact fitted preprocessing pipeline and reverse log1p target."""
    featured = add_calendar_features(input_df.copy())
    ordered = featured[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    transformed = preprocessor.transform(ordered).astype("float32")
    log_prediction = model.predict(transformed, verbose=0).reshape(-1)
    return np.maximum(0, np.expm1(np.clip(log_prediction, -20, 20)))


st.title("📈 PriceWise AI")
st.caption("Demand Forecasting & Revenue-Based Price Suggestions")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Optional: upload the retail CSV", type=["csv"])
    st.caption("The trained model and fitted preprocessor must be in the project's models folder.")

try:
    if uploaded is not None:
        df = load_dataset(uploaded)
        st.sidebar.success(f"Using {uploaded.name}")
    elif RAW_DATA_PATH.exists():
        df = load_default_data()
        st.sidebar.success(f"Using {RAW_DATA_PATH.name}")
    else:
        st.error("Dataset not found. Put the CSV in data/raw/ or upload it in the sidebar.")
        st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
    st.warning(
        "The prediction model is not ready in this project folder. "
        "The ZIP you supplied contained the preprocessor but not "
        "`models/demand_model.keras`. Copy that file from the project folder "
        "where training completed, then restart the app."
    )
    st.info("Expected model location: models/demand_model.keras")
    st.stop()

try:
    model, preprocessor = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the trained model or preprocessor: {exc}")
    st.stop()

st.success("Dataset, trained TensorFlow model, and preprocessor loaded.")

# Latest observed row for the selected product provides sensible starting values.
products = sorted(df["Product_ID"].dropna().astype(str).unique().tolist())
selected_product = st.selectbox("Choose product", products)
product_rows = df[df["Product_ID"].astype(str) == selected_product].sort_values("Date")
default_row = product_rows.iloc[-1]

st.subheader("1. Enter market conditions")
st.caption(
    "Starting values come from the latest record for this product. "
    "Change them to represent the conditions for the period you want to forecast."
)

with st.form("forecast_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        forecast_date = st.date_input(
            "Forecast date", value=(pd.Timestamp(df["Date"].max()) + pd.Timedelta(days=1)).date()
        )
        current_price = st.number_input(
            "Current selling price", min_value=0.01,
            value=float(max(default_row["Price"], 0.01)), step=1.0
        )
        discount = st.number_input(
            "Discount", min_value=0.0, value=float(max(default_row["Discount"], 0.0)), step=0.5
        )
        competitor_price = st.number_input(
            "Competitor price", min_value=0.01,
            value=float(max(default_row["Competitor_Price"], 0.01)), step=1.0
        )
    with col2:
        base_sales = st.number_input(
            "Base sales", min_value=0.0, value=float(max(default_row["Base_Sales"], 0.0)), step=100.0
        )
        marketing_effect = st.number_input(
            "Marketing effect", value=float(default_row["Marketing_Effect"]), step=0.1
        )
        seasonal_effect = st.number_input(
            "Seasonal effect", value=float(default_row["Seasonal_Effect"]), step=0.1
        )
    with col3:
        stock_availability = st.number_input(
            "Stock availability", min_value=0.0,
            value=float(max(default_row["Stock_Availability"], 0.0)), step=10.0
        )
        campaign_values = ["Unknown"] + sorted(
            df["Marketing_Campaign"].dropna().astype(str).unique().tolist()
        )
        campaign_default = str(default_row["Marketing_Campaign"]) if pd.notna(default_row["Marketing_Campaign"]) else "Unknown"
        campaign = st.selectbox(
            "Marketing campaign", campaign_values,
            index=campaign_values.index(campaign_default) if campaign_default in campaign_values else 0
        )
        season_values = sorted(df["Seasonal_Trend"].dropna().astype(str).unique().tolist())
        season_default = str(default_row["Seasonal_Trend"])
        season = st.selectbox(
            "Season", season_values,
            index=season_values.index(season_default) if season_default in season_values else 0
        )
        holiday_options = sorted(df["Public_Holiday"].dropna().astype(str).unique().tolist())
        holiday_default = str(default_row["Public_Holiday"])
        holiday = st.selectbox(
            "Public holiday", holiday_options,
            index=holiday_options.index(holiday_default) if holiday_default in holiday_options else 0
        )

    st.markdown("**Price-testing range**")
    range_percent = st.slider(
        "Test prices within this percentage above and below the current price",
        min_value=5, max_value=40, value=20, step=5
    )
    submitted = st.form_submit_button("Forecast demand and suggest a price", type="primary")

if submitted:
    base_input = {
        "Date": pd.Timestamp(forecast_date),
        "Product_ID": str(selected_product),
        "Base_Sales": float(base_sales),
        "Marketing_Campaign": str(campaign),
        "Marketing_Effect": float(marketing_effect),
        "Seasonal_Trend": str(season),
        "Seasonal_Effect": float(seasonal_effect),
        "Price": float(current_price),
        "Discount": float(discount),
        "Competitor_Price": float(competitor_price),
        "Stock_Availability": float(stock_availability),
        "Public_Holiday": str(holiday),
    }

    try:
        current_df = pd.DataFrame([base_input])
        current_demand = float(predict_demand(current_df, model, preprocessor)[0])
        current_revenue = current_price * current_demand

        # Nine evenly spaced candidates, including the current price.
        candidate_prices = np.linspace(
            current_price * (1 - range_percent / 100),
            current_price * (1 + range_percent / 100),
            9
        )
        candidate_prices = np.unique(np.append(candidate_prices, current_price))
        candidate_rows = []
        for candidate in candidate_prices:
            row = dict(base_input)
            row["Price"] = float(candidate)
            candidate_rows.append(row)

        candidate_df = pd.DataFrame(candidate_rows)
        predicted = predict_demand(candidate_df, model, preprocessor)
        results = pd.DataFrame({
            "Test price": candidate_prices,
            "Predicted demand": predicted,
            "Expected revenue": candidate_prices * predicted,
        }).sort_values("Test price").reset_index(drop=True)

        best = results.loc[results["Expected revenue"].idxmax()]
        st.subheader("2. Demand forecast")
        m1, m2 = st.columns(2)
        m1.metric("Predicted demand at current price", f"{current_demand:,.0f} units")
        m2.metric("Expected revenue at current price", f"{current_revenue:,.2f}")

        st.subheader("3. Price suggestion")
        r1, r2, r3 = st.columns(3)
        r1.metric("Suggested selling price", f"{best['Test price']:,.2f}")
        r2.metric("Predicted demand at suggested price", f"{best['Predicted demand']:,.0f} units")
        r3.metric("Expected revenue", f"{best['Expected revenue']:,.2f}")

        change = best["Expected revenue"] - current_revenue
        st.write(
            f"Estimated revenue difference versus current price: **{change:,.2f}** "
            f"({(change / current_revenue * 100):+.1f}% when current revenue is positive)."
            if current_revenue > 0 else
            f"Estimated revenue difference versus current price: **{change:,.2f}**."
        )
        st.write("**Candidate price comparison**")
        display_results = results.rename(columns={
            "Test price": "Selling price",
            "Predicted demand": "Predicted demand (units)",
            "Expected revenue": "Expected revenue",
        }).copy()
        st.dataframe(
            display_results.style.format({
                "Selling price": "{:,.2f}",
                "Predicted demand (units)": "{:,.0f}",
                "Expected revenue": "{:,.2f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        chart = results.set_index("Test price")[["Expected revenue"]]
        st.line_chart(chart, height=260)

        st.caption(
            "The suggestion maximizes predicted revenue (selling price × predicted demand) "
            "within the selected test range. It does not maximize profit because the dataset "
            "does not contain unit cost."
        )
    except Exception as exc:
        st.error(f"Prediction could not be completed: {exc}")

with st.expander("Model notes and limitations"):
    st.write(
        "- The app uses the saved TensorFlow/Keras MLP and the exact fitted preprocessing pipeline.\n"
        "- The model was trained on log1p(Demand); predictions are converted back using expm1.\n"
        "- Price suggestions are scenario comparisons, not proof that changing price causes demand to change.\n"
        "- The observed price-demand correlation in the dataset was weak. Treat price suggestions as experimental until price sensitivity is validated.\n"
        "- Stock availability and base sales must genuinely be known before the forecast period. If either is only recorded after sales occur, it can cause data leakage and the model must be retrained without it."
    )
