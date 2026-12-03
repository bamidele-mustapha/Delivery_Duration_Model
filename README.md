Delivery Time Predictor

A Streamlit app that estimates how many minutes a food-delivery order will take, using an
XGBoost model trained on historical delivery data.

Live app: [add your Streamlit link here]

What it does
Enter order details (store, items, order value, time of day, platform estimates, courier availability)
and the app returns a predicted delivery time with a likely range based on the model's typical error.

Model
- Target: delivery duration in minutes (order placed to delivered), orders between 2 and 120 minutes.
- Models compared: Linear Regression, Random Forest, tuned XGBoost (time-based train/test split).
- Test results for the selected model: RMSE 13.7 min, MAE 10.2 min, R² 0.38.
- The sidebar of the app shows these numbers from `delivery_model_config.json`.

Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

 Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `delivery_duration_model.joblib` | Trained scikit-learn pipeline (preprocessing + XGBoost) |
| `delivery_model_config.json` | Column lists and test metrics used by the app |
| `requirements.txt` | Dependencies (versions must match training) |
| `notebooks/` | Training notebook |

Limitations
- Portfolio project on historical data, not a production system.
- About 60% of predictions land within 10 minutes; remaining error likely comes from factors not in the
  data, such as restaurant preparation time, traffic and weather.
- Stores not seen in training are given the average store effect.

Author
Bamidele Mustapha Olanrewaju | www.linkedin.com/in/olanrewaju11
