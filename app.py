"""Streamlit app: predict food-delivery duration from order details."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_PATH = BASE / "delivery_duration_model.joblib"      # single-file pipeline (older format)
PRE_PATH = BASE / "preprocessor.joblib"                    # portable format, part 1
BOOSTER_PATH = BASE / "xgb_model.json"                     # portable format, part 2
CONFIG_PATH = BASE / "delivery_model_config.json"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Delivery Time Predictor", page_icon="🛵", layout="centered")


@st.cache_resource
def load_artifacts():
    """Load the model. Prefers the portable format (preprocessor.joblib + xgb_model.json),
    which avoids XGBoost version problems; falls back to the single joblib pipeline."""
    config = json.loads(CONFIG_PATH.read_text())
    if PRE_PATH.exists() and BOOSTER_PATH.exists():
        import xgboost as xgb
        pre = joblib.load(PRE_PATH)
        reg = xgb.XGBRegressor()
        reg.load_model(str(BOOSTER_PATH))
        predict = lambda X: reg.predict(pre.transform(X))
    else:
        model = joblib.load(MODEL_PATH)
        pre = model.named_steps["preprocessor"]
        predict = model.predict
    cats = pre.named_transformers_["cat"].categories_          # same order as categorical_cols
    options = {c: [str(v) for v in vals] for c, vals in zip(config["categorical_cols"], cats)}
    known_stores = set(int(s) for s in pre.named_transformers_["store"].categories_[0])
    return predict, config, options, known_stores


try:
    predict_fn, config, options, known_stores = load_artifacts()
except Exception as exc:
    st.error("Could not load the model files. Check that the model files and "
             "`delivery_model_config.json` are in the same folder as app.py, and that the library "
             "versions in requirements.txt match the ones used for training.")
    st.exception(exc)
    st.stop()

metrics = config.get("test_metrics", {})
num_cols = config["numerical_cols"]

# ------------------------------------------------------------------ header
st.title("🛵 Delivery Time Predictor")
st.write("Enter the details of an order to estimate how many **minutes** it will take to be delivered.")

with st.sidebar:
    st.header("About the model")
    st.write("Gradient-boosted trees (XGBoost) trained on historical delivery orders.")
    if metrics:
        st.metric("Typical error (MAE)", f"{metrics.get('MAE', float('nan')):.1f} min")
        st.metric("RMSE", f"{metrics.get('RMSE', float('nan')):.1f} min")
        st.metric("R²", f"{metrics.get('R2', float('nan')):.2f}")
        if "within_10_min_%" in metrics:
            st.metric("Predictions within 10 min", f"{metrics['within_10_min_%']:.0f}%")
    st.caption("Scores come from a held-out test set of the latest orders. "
               "This is a portfolio project, not a production system.")

# ------------------------------------------------------------------ inputs
st.subheader("Order")
c1, c2, c3 = st.columns(3)
store_category = c1.selectbox("Store category", options["store_category"])
market_id = c2.selectbox("Market", options["market_id"])
order_method = c3.selectbox("Order method", options["order_method"])

store_id = st.number_input("Store ID", min_value=1, value=int(sorted(known_stores)[0]) if known_stores else 1, step=1)
if int(store_id) not in known_stores:
    st.caption("ℹ️ This store was not in the training data, so the model uses the average store effect.")

c1, c2 = st.columns(2)
total_items = c1.number_input("Total items", min_value=1, value=3, step=1)
distinct_item_count = c2.number_input("Distinct items", min_value=1, max_value=int(total_items),
                                      value=min(2, int(total_items)), step=1)
c1, c2, c3 = st.columns(3)
order_value = c1.number_input("Order value ($)", min_value=0.5, value=35.0, step=1.0)
cheapest_item_price = c2.number_input("Cheapest item ($)", min_value=0.1, value=6.0, step=0.5)
costliest_item_price = c3.number_input("Costliest item ($)", min_value=float(cheapest_item_price),
                                       value=max(14.0, float(cheapest_item_price)), step=0.5)

st.subheader("When")
c1, c2 = st.columns(2)
order_hour = c1.slider("Hour of day (0-23)", 0, 23, 19)
day_name = c2.selectbox("Day of week", DAYS, index=4)
order_day_of_week = DAYS.index(day_name)

st.subheader("Platform estimates")
c1, c2 = st.columns(2)
estimated_order_place_duration = c1.number_input("Estimated order-placement time (seconds)",
                                                 min_value=0, value=300, step=30)
est_drive_secs = c2.number_input("Estimated drive time, store to customer (seconds)",
                                 min_value=0, value=600, step=30)

st.subheader("Courier availability")
dasher_known = st.checkbox("I know the current courier availability", value=True)
if dasher_known:
    c1, c2, c3 = st.columns(3)
    dashers_on_shift = c1.number_input("Couriers on shift", min_value=0, value=20, step=1)
    dashers_busy = c2.number_input("Couriers busy", min_value=0, value=12, step=1)
    waiting_orders = c3.number_input("Orders waiting", min_value=0, value=15, step=1)
else:
    dashers_on_shift = dashers_busy = waiting_orders = np.nan

extra = {}
for col, label in [("store_orders_last_60min", "Orders at this store in the last 60 min"),
                   ("market_orders_last_60min", "Orders in this market in the last 60 min")]:
    if col in num_cols:
        extra[col] = st.number_input(label, min_value=0, value=0, step=1)

# ------------------------------------------------------------------ features (same as training)
on_shift = dashers_on_shift if (dasher_known and dashers_on_shift > 0) else np.nan
row = {
    "total_items": total_items,
    "order_value": order_value,
    "distinct_item_count": distinct_item_count,
    "cheapest_item_price": cheapest_item_price,
    "costliest_item_price": costliest_item_price,
    "dashers_on_shift": dashers_on_shift,
    "dashers_busy": dashers_busy,
    "waiting_orders": waiting_orders,
    "estimated_order_place_duration": estimated_order_place_duration,
    "est_drive_secs": est_drive_secs,
    "order_hour": order_hour,
    "order_day_of_week": order_day_of_week,
    "is_weekend": int(order_day_of_week >= 5),
    "dasher_info_missing": int(not dasher_known),
    "dasher_busy_ratio": dashers_busy / on_shift if pd.notna(on_shift) else np.nan,
    "orders_per_dasher": waiting_orders / on_shift if pd.notna(on_shift) else np.nan,
    "avg_item_price": order_value / total_items,
    "price_range": costliest_item_price - cheapest_item_price,
    "item_diversity_ratio": distinct_item_count / total_items,
    "est_total_trip_min": (estimated_order_place_duration + est_drive_secs) / 60,
    "store_category": store_category,
    "market_id": market_id,
    "order_method": order_method,
    "store_id": int(store_id),
    **extra,
}
columns = num_cols + config["categorical_cols"] + config["store_cols"]
X = pd.DataFrame([row])[columns]

# ------------------------------------------------------------------ prediction
st.divider()
if st.button("Predict delivery time", type="primary", use_container_width=True):
    pred = float(predict_fn(X)[0])
    mae = metrics.get("MAE")
    st.success(f"Estimated delivery time: **{pred:.0f} minutes**")
    c1, c2 = st.columns(2)
    c1.metric("Prediction", f"{pred:.0f} min")
    if mae:
        c2.metric("Likely range", f"{max(pred - mae, 0):.0f} – {pred + mae:.0f} min",
                  help="Prediction ± the model's typical error (MAE) on test data.")
    st.caption(f"For reference, the platform's own trip estimate (order placement + driving) is "
               f"{row['est_total_trip_min']:.0f} minutes. It leaves out restaurant preparation time, "
               f"which is why real deliveries usually take longer.")
    with st.expander("Features sent to the model"):
        st.dataframe(X.T.rename(columns={0: "value"}).astype(str))
