import pandas as pd
from prophet import Prophet
import plotly.express as px
import os
import warnings

# Suppress informational messages from Prophet for a cleaner output
warnings.filterwarnings("ignore", category=FutureWarning)

print("--- SCRIPT 3: FORECASTING WEEKLY DEMAND WITH PROPHET ---")

# --- STEP 1: LOAD THE LARGE SYNTHETIC WEEKLY DATA ---
# This is the rich, multi-file dataset created by the SDV script.
input_dir = '../data/simulated'
print(f"\nLoading synthetic weekly data from the '{input_dir}/' directory...")
try:
    synthetic_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]
    if not synthetic_files:
        raise FileNotFoundError
    print(f"Found {len(synthetic_files)} synthetic data files to forecast.")
except FileNotFoundError:
    print(f"\nERROR: Could not find the '{input_dir}/' directory or it is empty.")
    print("Please run the '2_simulate_with_sdv.py' script first.")
    exit()
print("-" * 70)


# --- STEP 2: LOOP, MODEL, AND FORECAST FOR EACH VEGETABLE ---
# We will build one expert model for each vegetable using its large synthetic dataset.
print("\nStarting the weekly forecasting loop...")

all_forecasts = [] # An empty list to store the results from each model

for filename in synthetic_files:
    forecast = []
    # Extract the crop name from the filename, e.g., 'synthetic_Okra.csv' -> 'Okra'
    crop_name = filename.replace('synthetic_', '').replace('.csv', '')
    print(f"  -> Forecasting for: {crop_name}")

    # 1. Load the synthetic data for the current vegetable.
    # The data is already in the perfect 'ds', 'y' format.
    file_path = os.path.join(input_dir, filename)
    df_synthetic = pd.read_csv(file_path)
    df_synthetic['ds'] = pd.to_datetime(df_synthetic['ds'])

    # 2. Instantiate and configure a new Prophet model
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)

    # 3. Fit the model to the large synthetic dataset
    # This makes the model very robust at learning the seasonal patterns.
    model.fit(df_synthetic)

    # 4. Create a future dataframe for the forecast period.
    # We will forecast for the next full year (52 weeks).
    future = model.make_future_dataframe(periods=52, freq='W')


    # 6. Store the results for plotting
    forecast['crop_name'] = crop_name
    all_forecasts.append(forecast)

print("\nForecasting loop complete.")
print("-" * 70)

# --- STEP 3: CONSOLIDATE AND VISUALIZE THE FORECASTS ---
print("\nConsolidating all weekly forecasts for visualization...")
df_final_forecast = pd.concat(all_forecasts)

# Filter for the future forecast period to plot
last_historical_date = df_synthetic['ds'].max()
df_to_plot = df_final_forecast[df_final_forecast['ds'] > last_historical_date].copy()


# Rename columns for a clean and professional-looking plot legend
df_to_plot.rename(columns={
    'ds': 'Week',
    'yhat': 'Forecasted Weekly Demand',
    'crop_name': 'Vegetable'
}, inplace=True)

print("Generating an interactive plot of the future weekly demand...")

# Create the interactive line chart using Plotly Express
fig = px.line(
    df_to_plot,
    x='Week',
    y='Forecasted Weekly Demand',
    color='Vegetable',
    title='Forecasted Weekly Demand for Vegetables (Next 52 Weeks)',
    labels={'Vegetable': 'Crop Name'}
)

# Customize the plot to make it look clean and professional
fig.update_layout(
    xaxis_title='Week of the Year',
    yaxis_title='Predicted Weekly Ordered Quantity (in units)',
    legend_title='Vegetable'
)

# --- STEP 4: SAVE THE INTERACTIVE PLOT ---
# The plot is saved as a self-contained HTML file.
plot_filename = 'vegetable_demand_forecast_weekly.html'
fig.write_html(plot_filename)

print(f"\nSUCCESS! An interactive forecast plot has been saved as '{plot_filename}'")
print("You can now open this file in your browser to see the results.")
print("\n--- SCRIPT 3 COMPLETE ---")

