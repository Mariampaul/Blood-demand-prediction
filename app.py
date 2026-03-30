
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Blood Demand Prediction System", layout="wide")

st.title("🩸 Blood Demand Prediction System")
st.subheader("A+ Blood Group Forecasting using ANN")

st.write("This system predicts future monthly blood demand for A+ blood group.")

model = joblib.load("ann_A_plus_model.pkl")
scaler_X = joblib.load("scaler_X_A_plus.pkl")
scaler_y = joblib.load("scaler_y_A_plus.pkl")

uploaded_file = st.file_uploader("Upload your blood demand Excel file", type=["xlsx"])

if uploaded_file is not None:
    data = pd.read_excel(uploaded_file)
    data.columns = data.columns.str.strip().str.lower().str.replace(' ', '_')

    st.write("### Uploaded Data Preview")
    st.dataframe(data.head())

    required_columns = ['date', 'blood_group', 'units_required']
    missing_cols = [col for col in required_columns if col not in data.columns]

    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
    else:
        data['date'] = pd.to_datetime(data['date'], format='%m-%Y', errors='coerce')
        data = data.dropna(subset=['date'])

        a_plus = data[data['blood_group'] == 'A+'].copy()

        if a_plus.empty:
            st.warning("No A+ blood group records found.")
        else:
            a_plus = a_plus[['date', 'units_required']]
            a_plus = a_plus.groupby('date')['units_required'].sum().reset_index()
            a_plus.set_index('date', inplace=True)
            a_plus = a_plus.asfreq('MS')
            a_plus['units_required'] = a_plus['units_required'].fillna(0)

            a_plus['month'] = a_plus.index.month
            a_plus['year'] = a_plus.index.year
            a_plus['lag1'] = a_plus['units_required'].shift(1)
            a_plus['lag2'] = a_plus['units_required'].shift(2)
            a_plus = a_plus.dropna()

            st.write("### Processed A+ Data")
            st.dataframe(a_plus.tail())

            future_periods = st.slider("Select number of months to forecast", 1, 12, 6)

            if st.button("Generate Forecast"):
                last_date = a_plus.index[-1]

                future_dates = pd.date_range(
                    start=last_date + pd.DateOffset(months=1),
                    periods=future_periods,
                    freq='MS'
                )

                last_lag1 = a_plus['units_required'].iloc[-1]
                last_lag2 = a_plus['units_required'].iloc[-2]

                future_predictions = []

                for future_date in future_dates:
                    month = future_date.month
                    year = future_date.year

                    future_input = pd.DataFrame({
                        'month': [month],
                        'year': [year],
                        'lag1': [last_lag1],
                        'lag2': [last_lag2]
                    })

                    future_input_scaled = scaler_X.transform(future_input)
                    pred_scaled = model.predict(future_input_scaled)
                    pred = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0, 0]

                    pred = max(0, round(pred))
                    future_predictions.append(pred)

                    last_lag2 = last_lag1
                    last_lag1 = pred

                forecast_df = pd.DataFrame({
                    'date': future_dates,
                    'forecast_units_required': future_predictions
                })

                forecast_df.set_index('date', inplace=True)

                st.write("## Forecast Results")
                st.dataframe(forecast_df)

                fig, ax = plt.subplots(figsize=(12, 6))
                ax.plot(a_plus.index, a_plus['units_required'], marker='o', label='Historical A+ Demand')
                ax.plot(forecast_df.index, forecast_df['forecast_units_required'], marker='o', linestyle='--', label='Forecast A+ Demand')
                ax.set_title('A+ Blood Demand Forecast using ANN')
                ax.set_xlabel('Date')
                ax.set_ylabel('Units Required')
                ax.legend()
                ax.grid(True)

                st.pyplot(fig)

                csv = forecast_df.to_csv().encode('utf-8')
                st.download_button(
                    label="Download Forecast as CSV",
                    data=csv,
                    file_name='A_plus_forecast.csv',
                    mime='text/csv'
                )
