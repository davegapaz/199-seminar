import pandas as pd
import os

print("--- SCRIPT 1: AGGREGATING AND PREPARING PROPHET-READY DATA ---")

# --- STEP 1: LOAD THE RAW 3.75-YEAR TRANSACTIONAL DATA ---
input_filename = '../data/raw/3_year_sales_data.csv'
print(f"\nLoading raw transactional data from '{input_filename}'...")
try:
    df_raw = pd.read_csv(input_filename)
    df_raw['date'] = pd.to_datetime(df_raw['date'])
    print(f"Load successful. Raw data has {len(df_raw)} rows.")
except FileNotFoundError:
    print(f"\nERROR: '{input_filename}' not found.")
    print("Please make sure the CSV file is in the same directory.")
    exit()
print("-" * 70)


# --- STEP 2: FILTER FOR THE 'VEGETABLE' CATEGORY ---
# We are focusing our demand forecast specifically on vegetables.
print("\nFiltering data to include only the 'vegetable' category...")
df_veg = df_raw[df_raw['category'] == 'vegetable'].copy()
print(f"Filtered data now has {len(df_veg)} vegetable sales transactions.")
print("-" * 70)


# --- STEP 3: AGGREGATE TO WEEKLY TOTALS PER CROP (CORRECTED METHOD) ---
# This is the corrected and more stable way to perform the aggregation.
print("\nResampling sales data into weekly totals for each vegetable...")

# First, set the 'date' as the index. This makes time-series operations more robust.
df_veg_indexed = df_veg.set_index('date')

# Now, group by 'crop_name', then resample each group weekly and sum the quantity.
df_weekly = (df_veg_indexed.groupby('crop_name')['ordered_qty']
             .resample('W').sum()
             .reset_index())

print("Aggregation to weekly totals successful.")
print("-" * 70)


# --- STEP 4: PIVOT AND UN-PIVOT TO HANDLE ZERO-SALE WEEKS ---
# This step remains the same. It ensures every vegetable has a value for every week.
print("\nPivoting and un-pivoting to create a continuous weekly timeline for all vegetables...")
df_pivot = df_weekly.pivot_table(
    index='date',
    columns='crop_name',
    values='ordered_qty'
).fillna(0)

df_long = df_pivot.reset_index().melt(
    id_vars='date',
    var_name='crop_name',
    value_name='y'
)
print("Continuous timeline created successfully.")
print("-" * 70)

# --- STEP 5: SAVE A SEPARATE, PROPHET-READY FILE FOR EACH VEGETABLE ---
# This step also remains the same.
output_dir = '../data/aggregated'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
print(f"Saving a separate, Prophet-ready CSV for each vegetable in the '{output_dir}/' directory...")

df_long.rename(columns={'date': 'ds'}, inplace=True)

unique_crops = df_long['crop_name'].unique()
for crop in unique_crops:
    df_crop_final = df_long[df_long['crop_name'] == crop][['ds', 'y']]
    output_filename = os.path.join(output_dir, f'{crop}.csv')
    df_crop_final.to_csv(output_filename, index=False)
    print(f" -> Saved '{output_filename}'")

print(f"\nSUCCESS! All {len(unique_crops)} vegetable datasets are now prepared and saved.")
print("Each file is correctly formatted and ready for the SDV and Prophet scripts.")
print("\n--- SCRIPT 1 COMPLETE ---")

