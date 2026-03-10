import pandas as pd
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata.single_table import SingleTableMetadata
import os, warnings
from sdv.evaluation.single_table import evaluate_quality, get_column_plot
import numpy as np

print("--- SCRIPT 2: SIMULATING DATA FOR EACH VEGETABLE WITH SDV ---")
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
    if not prepared_files:
        raise FileNotFoundError
    print(f"Found {len(prepared_files)} prepared data files to simulate.")
except FileNotFoundError:
    print(f"\nERROR: Could not find the '{input_dir}/' directory or it is empty.")
    print("Please run the '1_aggregate_weekly_data.py' script first.")
    exit()
print("-" * 70)


# --- STEP 2: LOOP AND SIMULATE FOR EACH VEGETABLE ---
print("\nStarting simulation loop for each vegetable...")

for filename in prepared_files:
    # Extract the crop name from the filename, e.g., 'prophet_ready_Okra.csv' -> 'Okra'
    crop_name = filename.replace('prophet_ready_', '').replace('.csv', '')
    print(f"  -> Simulating data for: {crop_name}")

    # 1. Load the clean, prepared data for the current vegetable
    file_path = os.path.join(input_dir, filename)
    df_clean = pd.read_csv(file_path)
    df_clean['ds'] = pd.to_datetime(df_clean['ds'])

    # 2. Instantiate the Metadata and GaussianCopulaSynthesizer

    # 2.1 Create a metadata object that describes the data's structure
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(data=df_clean)

    # 2.2 Save metadata to a file for reproducibility (optional)
    metadata_filepath = os.path.join(output_dir_metadata, f'{crop_name}_metadata.json')
    metadata.save_to_json(filepath=metadata_filepath)
    print(f"     ... Metadata blueprint saved to '{metadata_filepath}'")

    # 2.3 This creates an expert model just for this crop's sales pattern.
    # Initialize synthesizer with the metadata
    synthesizer = GaussianCopulaSynthesizer(metadata)

    # 2.4 Fit the data
    synthesizer.fit(df_clean)

    # 3. Generate a new, larger synthetic dataset
    # We can amplify the ~4 years of real data to 50 years of synthetic data.
    num_rows_to_generate = 50 * 52 # 50 years * 52 weeks/year
    synthetic_data = synthesizer.sample(num_rows=num_rows_to_generate)

    # 4. Save the final synthetic dataset
    output_filename = os.path.join(output_dir_data, f'synthetic_{crop_name}.csv')
    synthetic_data.to_csv(output_filename, index=False)
    print(f"     ... Saved synthetic data to '{output_filename}'")

    # 5. evaluate the syntetic data quality
    print(f"     ... Evaluating synthetic data quality for {crop_name}:")
    
    # 4.1 QUANTITATIVE EVALUATION: Get a quality score
    # This report gives a score from 0 to 100 on how well the synthetic data
    # captures the statistical properties of the real data.
    quality_report = evaluate_quality(
        real_data=df_clean,
        synthetic_data=synthetic_data,
        metadata=metadata
    )
    # The report object prints a user-friendly summary to the console.
    quality_report.get_details('Column Shapes')

    # 4.2 VISUAL EVALUATION: Generate a comparison plot
    # This function creates a professional plot comparing the distributions.
    # We are interested in the 'y' column, which holds the sales quantity.
    fig = get_column_plot(
        real_data=df_clean,
        synthetic_data=synthetic_data,
        column_name='y',
        metadata=metadata
    )
    
    # Save the plot as an interactive HTML file to be shown during the demo.
    plot_filename = os.path.join(output_dir_eval, f'evaluation_plot_{crop_name}.html')
    fig.write_html(plot_filename)
    print(f"     ... Evaluation plot saved to '{plot_filename}'")
    print("-" * 40)


print("\nSimulation loop complete.")
print(f"\nSUCCESS! All synthetic datasets have been saved to the '{output_dir_data}/' directory.")
print("These files are now ready for the forecasting stage.")
print("\n--- SCRIPT 2 COMPLETE ---")

