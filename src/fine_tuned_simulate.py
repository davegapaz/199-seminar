import pandas as pd
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata.single_table import SingleTableMetadata
from sdv.evaluation.single_table import evaluate_quality, get_column_plot
import os
import warnings
import numpy as np

print("--- SCRIPT 2: SIMULATING AND EVALUATING DATA WITH SDV (WITH LOG TRANSFORMATION) ---")
warnings.filterwarnings('ignore', message="The 'SingleTableMetadata' is deprecated.*", category=FutureWarning)

# --- STEP 1: DEFINE INPUT AND OUTPUT DIRECTORIES ---
input_dir = '../data/aggregated'
output_dir_data = '../data/simulated'
output_dir_metadata = '../data/metadata'
output_dir_eval = '../data/sdv_evaluations'

# Create directories if they don't exist
for path in [output_dir_data, output_dir_metadata, output_dir_eval]:
    if not os.path.exists(path):
        os.makedirs(path)

print(f"\nLooking for prepared data in '{input_dir}/'...")
try:
    prepared_files = [f for f in os.listdir(input_dir) if f.endswith('.csv')]
    if not prepared_files: raise FileNotFoundError
    print(f"Found {len(prepared_files)} prepared data files to simulate.")
except FileNotFoundError:
    print(f"\nERROR: Could not find the '{input_dir}/' directory or it is empty.")
    print("Please run '1_aggregate_weekly_data.py' first.")
    exit()
print("-" * 70)


# --- STEP 2: LOOP, SIMULATE, AND EVALUATE FOR EACH VEGETABLE ---
print("\nStarting simulation and evaluation loop for each vegetable...")

for filename in prepared_files:
    crop_name = filename.replace('prophet_ready_', '').replace('.csv', '')
    print(f"  -> Processing: {crop_name}")

    # 1. Load the "real" data for comparison
    file_path = os.path.join(input_dir, filename)
    df_real = pd.read_csv(file_path)
    df_real['ds'] = pd.to_datetime(df_real['ds'])

    # --- NEW STEP 2: APPLY LOG TRANSFORMATION ---
    # We apply log(y + 1) to "tame" the skewed sales data.
    # This helps the GaussianCopula model learn the distribution more effectively.
    df_transformed = df_real.copy()
    df_transformed['y'] = np.log1p(df_transformed['y'])
    print("     ... Applied Log Transformation to real data.")

    # 3. Instantiate and fit the synthesizer ON THE TRANSFORMED DATA
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=df_transformed)
    metadata_filepath = os.path.join(output_dir_metadata, f'{crop_name}_metadata.json')
    metadata.save_to_json(filepath=metadata_filepath)
    print(f"     ... Metadata blueprint saved.")
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(df_transformed)

    # 4. Generate the synthetic dataset (it will be in the transformed scale)
    num_rows_to_generate = 50 * 52
    df_synthetic_transformed = synthesizer.sample(num_rows=num_rows_to_generate)
    
    # --- NEW STEP 5: APPLY INVERSE TRANSFORMATION ---
    # We use exponentiation (np.expm1) to convert the synthetic data back
    # to its original sales scale. We also ensure no negative sales values.
    df_synthetic = df_synthetic_transformed.copy()
    df_synthetic['y'] = np.expm1(df_synthetic['y'])
    df_synthetic['y'] = df_synthetic['y'].clip(lower=0) # Ensure no negative sales
    print(f"     ... Generated and inverse-transformed {num_rows_to_generate} rows of synthetic data.")

    # 6. Save the final synthetic data (now in the correct scale)
    output_filename = os.path.join(output_dir_data, f'synthetic_{crop_name}.csv')
    df_synthetic.to_csv(output_filename, index=False)
    print(f"     ... Saved final synthetic data.")

    # 7. Evaluate the synthetic data quality
    print(f"     ... Evaluating synthetic data quality for {crop_name}:")
    quality_report = evaluate_quality(
        real_data=df_real,
        synthetic_data=df_synthetic,
        metadata=metadata
    )
    quality_report.get_details('Column Shapes')

    # 8. Generate a visual comparison plot
    fig = get_column_plot(
        real_data=df_real,
        synthetic_data=df_synthetic,
        column_name='y',
        metadata=metadata
    )
    plot_filename = os.path.join(output_dir_eval, f'evaluation_plot_{crop_name}.html')
    fig.write_html(plot_filename)
    print(f"     ... Evaluation plot saved to '{plot_filename}'")
    print("-" * 40)

print("\nSimulation loop complete.")
print("\n--- SCRIPT 2 COMPLETE ---")

