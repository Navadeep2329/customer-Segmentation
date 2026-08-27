"""
Initialization and pipeline runner script.
Processes the baseline dataset, trains K-Means, computes evaluation curves,
generates dynamic insights, and saves outputs.
"""

import os
import sys
import json
import pandas as pd

# Add project root to sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.preprocessing import preprocess_data
from src.rfm import calculate_rfm
from src.clustering import train_kmeans
from src.insights import generate_segment_profiles

def run_pipeline(input_csv=None, n_clusters=None):
    if input_csv is None:
        input_csv = os.path.join(BASE_DIR, 'data', 'online_retail.csv')
    
    print(f"Loading dataset from: {input_csv} ...")
    df_raw = pd.read_csv(input_csv)
    print(f"Raw record count: {len(df_raw):,}")

    print("Cleaning and preprocessing transaction data...")
    df_clean, prep_stats = preprocess_data(df_raw)
    print(f"Cleaned records: {len(df_clean):,} (Removed {prep_stats['rows_removed']:,} records)")

    print("Calculating RFM metrics & applying log transformations...")
    rfm_df, rfm_summary = calculate_rfm(df_clean)
    print(f"Unique customers: {len(rfm_df):,}")

    print("Evaluating K-Means clustering (K=2..10) and training model...")
    models_dir = os.path.join(BASE_DIR, 'models')
    clustered_df, kmeans, scaler, metadata = train_kmeans(
        rfm_df, 
        n_clusters=n_clusters, 
        models_dir=models_dir
    )
    print(f"Trained K-Means with K={metadata['n_clusters']}. Silhouette Score: {metadata['final_silhouette_score']}")

    print("Generating dynamic business personas and actionable strategies...")
    kpis, profiles = generate_segment_profiles(clustered_df)

    # Attach Segment Name to Customer DataFrame
    seg_name_map = {p['cluster_id']: p['segment_name'] for p in profiles}
    clustered_df['Segment'] = clustered_df['Cluster'].map(seg_name_map)

    # Persist results to outputs/
    outputs_dir = os.path.join(BASE_DIR, 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)
    
    output_csv = os.path.join(outputs_dir, 'segmented_customers.csv')
    # Save clean customer table
    export_cols = ['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Cluster', 'Segment']
    clustered_df[export_cols].to_csv(output_csv, index=False)
    print(f"Exported segmented customers to {output_csv}")

    output_json = os.path.join(outputs_dir, 'cluster_summary.json')
    summary_payload = {
        'preprocessing_stats': prep_stats,
        'rfm_summary': rfm_summary,
        'kpis': kpis,
        'profiles': profiles,
        'metadata': metadata
    }
    with open(output_json, 'w') as f:
        json.dump(summary_payload, f, indent=2)
    print(f"Exported summary metadata to {output_json}")

    print("\n--- SEGMENTATION RESULTS SUMMARY ---")
    for p in profiles:
        print(f"[{p['segment_name']}] (Cluster {p['cluster_id']})")
        print(f"  Customers: {p['customer_count']:,} ({p['customer_pct']}%) | Revenue: ${p['total_revenue']:,.2f} ({p['revenue_pct']}%)")
        print(f"  Avg Recency: {p['avg_recency']} days | Avg Frequency: {p['avg_frequency']} orders | Avg Spend: ${p['avg_monetary']:,.2f}")
        print(f"  Action Priority: {p['priority']} | Strategy: {p['strategy']}\n")

    return summary_payload, clustered_df

if __name__ == '__main__':
    run_pipeline()
