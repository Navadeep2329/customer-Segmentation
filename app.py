"""
Customer Segmentation Web Application - Flask Backend & REST API
Provides endpoints for data upload, ML segmentation, cluster evaluation,
dynamic insights, customer exploration, and file downloads.
"""

import os
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

from src.preprocessing import preprocess_data, standardize_columns, validate_dataframe
from src.rfm import calculate_rfm
from src.clustering import train_kmeans, load_saved_model
from src.insights import generate_segment_profiles

app = Flask(__name__)
app.config['SECRET_KEY'] = 'customer-segmentation-secret-2026'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB max upload

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
DEFAULT_CSV = os.path.join(DATA_DIR, 'online_retail.csv')

for folder in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, UPLOAD_DIR]:
    os.makedirs(folder, exist_ok=True)

# In-memory cached state
CURRENT_DATA_SOURCE = DEFAULT_CSV
CACHED_CUSTOMERS_DF = None
CACHED_SUMMARY = None

def get_segmented_customers():
    """Loads segmented customers DataFrame from disk or memory."""
    global CACHED_CUSTOMERS_DF
    if CACHED_CUSTOMERS_DF is not None:
        return CACHED_CUSTOMERS_DF
    
    csv_path = os.path.join(OUTPUTS_DIR, 'segmented_customers.csv')
    if os.path.exists(csv_path):
        CACHED_CUSTOMERS_DF = pd.read_csv(csv_path)
        CACHED_CUSTOMERS_DF['CustomerID'] = CACHED_CUSTOMERS_DF['CustomerID'].astype(str)
        return CACHED_CUSTOMERS_DF
    return None

def get_cluster_summary():
    """Loads cluster summary JSON from disk or memory."""
    global CACHED_SUMMARY
    if CACHED_SUMMARY is not None:
        return CACHED_SUMMARY
    
    json_path = os.path.join(OUTPUTS_DIR, 'cluster_summary.json')
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            CACHED_SUMMARY = json.load(f)
            return CACHED_SUMMARY
    return None

@app.route('/')
def index():
    """Render the dashboard UI."""
    return render_template('index.html')

@app.route('/api/dashboard-summary', methods=['GET'])
def api_dashboard_summary():
    """Returns top-level KPIs and status."""
    summary = get_cluster_summary()
    if not summary:
        return jsonify({'status': 'empty', 'message': 'No model trained yet.'}), 200

    return jsonify({
        'status': 'success',
        'kpis': summary.get('kpis', {}),
        'metadata': {
            'n_clusters': summary.get('metadata', {}).get('n_clusters'),
            'silhouette_score': summary.get('metadata', {}).get('final_silhouette_score'),
            'training_timestamp': summary.get('metadata', {}).get('training_timestamp'),
            'data_source': os.path.basename(CURRENT_DATA_SOURCE)
        },
        'preprocessing_stats': summary.get('preprocessing_stats', {})
    })

@app.route('/api/evaluation', methods=['GET'])
def api_evaluation():
    """Returns Elbow Curve and Silhouette score comparisons."""
    summary = get_cluster_summary()
    if not summary or 'metadata' not in summary:
        return jsonify({'status': 'error', 'message': 'Model evaluation data not found.'}), 404

    eval_data = summary['metadata'].get('evaluation', {})
    return jsonify({
        'status': 'success',
        'evaluation': eval_data,
        'final_silhouette_score': summary['metadata'].get('final_silhouette_score'),
        'current_k': summary['metadata'].get('n_clusters')
    })

@app.route('/api/segments', methods=['GET'])
def api_segments():
    """Returns detailed segment profiles and marketing strategies."""
    summary = get_cluster_summary()
    if not summary or 'profiles' not in summary:
        return jsonify({'status': 'error', 'message': 'Segments not found.'}), 404

    return jsonify({
        'status': 'success',
        'profiles': summary['profiles']
    })

@app.route('/api/segment/<int:cluster_id>', methods=['GET'])
def api_segment_detail(cluster_id):
    """Returns deep-dive details and top customer samples for a specific segment."""
    summary = get_cluster_summary()
    customers_df = get_segmented_customers()

    if not summary or 'profiles' not in summary:
        return jsonify({'status': 'error', 'message': 'Segments not found.'}), 404

    profile = next((p for p in summary['profiles'] if p['cluster_id'] == cluster_id), None)
    if not profile:
        return jsonify({'status': 'error', 'message': f'Cluster {cluster_id} not found.'}), 404

    sample_customers = []
    if customers_df is not None:
        cluster_cust = customers_df[customers_df['Cluster'] == cluster_id].sort_values(by='Monetary', ascending=False)
        sample_customers = cluster_cust.head(15).to_dict(orient='records')

    return jsonify({
        'status': 'success',
        'profile': profile,
        'sample_customers': sample_customers
    })

@app.route('/api/upload', methods=['POST'])
def api_upload():
    """Handles CSV upload, validates columns, and returns dataset preview."""
    global CURRENT_DATA_SOURCE
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file uploaded.'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'Empty filename.'}), 400

    if not (file.filename.endswith('.csv') or file.filename.endswith('.xlsx') or file.filename.endswith('.xls')):
        return jsonify({'status': 'error', 'message': 'Invalid file format. Please upload a CSV or Excel file.'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    try:
        if filename.endswith('.csv'):
            df = pd.read_csv(filepath, nrows=1000) # Fast preview load
            full_len = sum(1 for _ in open(filepath, encoding='utf-8', errors='ignore')) - 1
        else:
            df = pd.read_excel(filepath, nrows=1000)
            full_len = len(df)

        df_std = standardize_columns(df)
        is_valid, missing_cols = validate_dataframe(df_std)
        if not is_valid:
            return jsonify({
                'status': 'error',
                'message': f"Dataset missing required columns: {', '.join(missing_cols)}. Expected columns include InvoiceNo, Quantity, InvoiceDate, UnitPrice, CustomerID."
            }), 400

        CURRENT_DATA_SOURCE = filepath

        preview_records = df_std.head(10).replace({np.nan: None}).to_dict(orient='records')
        unique_cust_approx = int(df_std['CustomerID'].dropna().nunique())

        return jsonify({
            'status': 'success',
            'filename': filename,
            'total_records': full_len,
            'preview_columns': df_std.columns.tolist(),
            'preview_data': preview_records,
            'approx_customers': unique_cust_approx,
            'message': 'File uploaded and validated successfully.'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Failed to process file: {str(e)}'}), 500

@app.route('/api/segment', methods=['POST'])
def api_segment():
    """Runs the complete segmentation pipeline on current dataset."""
    global CACHED_CUSTOMERS_DF, CACHED_SUMMARY, CURRENT_DATA_SOURCE
    req_data = request.get_json() or {}
    n_clusters = req_data.get('n_clusters')
    use_default = req_data.get('use_default', False)

    if use_default:
        CURRENT_DATA_SOURCE = DEFAULT_CSV

    if not os.path.exists(CURRENT_DATA_SOURCE):
        return jsonify({'status': 'error', 'message': 'Source dataset not found.'}), 404

    try:
        # 1. Load Data
        if CURRENT_DATA_SOURCE.endswith('.csv'):
            df_raw = pd.read_csv(CURRENT_DATA_SOURCE)
        else:
            df_raw = pd.read_excel(CURRENT_DATA_SOURCE)

        # 2. Preprocess
        df_clean, prep_stats = preprocess_data(df_raw)

        # 3. RFM Calculation & Skewness Transform
        rfm_df, rfm_summary = calculate_rfm(df_clean)

        # 4. K-Means Optimization & Training
        clustered_df, kmeans, scaler, metadata = train_kmeans(
            rfm_df, 
            n_clusters=n_clusters, 
            models_dir=MODELS_DIR
        )

        # 5. Dynamic Insights & Personas
        kpis, profiles = generate_segment_profiles(clustered_df)

        # Map segment names
        seg_name_map = {p['cluster_id']: p['segment_name'] for p in profiles}
        clustered_df['Segment'] = clustered_df['Cluster'].map(seg_name_map)

        # 6. Persist outputs
        export_cols = ['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Cluster', 'Segment']
        output_csv = os.path.join(OUTPUTS_DIR, 'segmented_customers.csv')
        clustered_df[export_cols].to_csv(output_csv, index=False)

        summary_payload = {
            'preprocessing_stats': prep_stats,
            'rfm_summary': rfm_summary,
            'kpis': kpis,
            'profiles': profiles,
            'metadata': metadata
        }
        with open(os.path.join(OUTPUTS_DIR, 'cluster_summary.json'), 'w') as f:
            json.dump(summary_payload, f, indent=2)

        # Update cached state
        CACHED_CUSTOMERS_DF = clustered_df[export_cols].copy()
        CACHED_SUMMARY = summary_payload

        return jsonify({
            'status': 'success',
            'message': f"Segmentation completed successfully with {metadata['n_clusters']} clusters.",
            'summary': summary_payload
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Segmentation error: {str(e)}'}), 500

@app.route('/api/customers', methods=['GET'])
def api_customers():
    """Returns paginated, searchable, sorted, and filtered customer list."""
    customers_df = get_segmented_customers()
    if customers_df is None or customers_df.empty:
        return jsonify({'status': 'empty', 'customers': [], 'total': 0, 'pages': 0}), 200

    df = customers_df.copy()

    # Search by CustomerID
    search_query = request.args.get('search', '').strip()
    if search_query:
        df = df[df['CustomerID'].str.contains(search_query, case=False, na=False)]

    # Filter by Segment
    segment_filter = request.args.get('segment', '').strip()
    if segment_filter and segment_filter != 'all':
        if segment_filter.isdigit():
            df = df[df['Cluster'] == int(segment_filter)]
        else:
            df = df[df['Segment'] == segment_filter]

    # Sorting
    sort_by = request.args.get('sort_by', 'Monetary')
    sort_dir = request.args.get('sort_dir', 'desc')
    if sort_by in df.columns:
        df = df.sort_values(by=sort_by, ascending=(sort_dir.lower() == 'asc'))

    # Pagination
    page = max(1, int(request.args.get('page', 1)))
    limit = max(5, min(200, int(request.args.get('limit', 20))))
    total_count = len(df)
    total_pages = max(1, int(np.ceil(total_count / limit)))
    start_idx = (page - 1) * limit
    end_idx = start_idx + limit

    paged_data = df.iloc[start_idx:end_idx].to_dict(orient='records')

    return jsonify({
        'status': 'success',
        'customers': paged_data,
        'page': page,
        'limit': limit,
        'total': total_count,
        'total_pages': total_pages
    })

@app.route('/api/scatter-data', methods=['GET'])
def api_scatter_data():
    """Returns sample points for 2D/3D scatter plots to ensure snappy browser rendering."""
    customers_df = get_segmented_customers()
    if customers_df is None or customers_df.empty:
        return jsonify({'status': 'empty', 'points': []}), 200

    # Subsample if large for 60fps Chart.js scatter performance
    sample_size = min(len(customers_df), 1500)
    sampled = customers_df.sample(n=sample_size, random_state=42)

    points = []
    for _, row in sampled.iterrows():
        points.append({
            'id': str(row['CustomerID']),
            'r': int(row['Recency']),
            'f': int(row['Frequency']),
            'm': round(float(row['Monetary']), 2),
            'cluster': int(row['Cluster']),
            'segment': str(row['Segment'])
        })

    return jsonify({
        'status': 'success',
        'total_sampled': len(points),
        'points': points
    })

@app.route('/api/download', methods=['GET'])
def api_download():
    """Allows user to download the segmented customers CSV file."""
    csv_path = os.path.join(OUTPUTS_DIR, 'segmented_customers.csv')
    if not os.path.exists(csv_path):
        return jsonify({'status': 'error', 'message': 'Export file not found. Please run segmentation first.'}), 404

    return send_file(
        csv_path,
        mimetype='text/csv',
        as_attachment=True,
        download_name='customer_segmentation_results.csv'
    )

@app.route('/api/reset-default', methods=['POST'])
def api_reset_default():
    """Resets the dataset and model to default UCI Online Retail baseline."""
    global CURRENT_DATA_SOURCE
    CURRENT_DATA_SOURCE = DEFAULT_CSV
    return api_segment()

if __name__ == '__main__':
    # Run initial pipeline if outputs don't exist yet
    if not os.path.exists(os.path.join(OUTPUTS_DIR, 'segmented_customers.csv')):
        from train_init import run_pipeline
        run_pipeline()
    
    port = int(os.environ.get('PORT', 5000))
    print(f"\n=======================================================")
    print(f"Customer Segmentation App running on http://127.0.0.1:{port}")
    print(f"=======================================================\n")
    app.run(host='0.0.0.0', port=port, debug=False)
