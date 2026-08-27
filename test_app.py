"""
End-to-End Test Suite for Customer Segmentation Web Application
Tests preprocessing, RFM calculation, clustering, insights, and Flask REST API endpoints.
"""

import os
import sys
import unittest
import json
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from app import app
from src.preprocessing import preprocess_data, standardize_columns, validate_dataframe
from src.rfm import calculate_rfm
from src.clustering import train_kmeans, evaluate_clusters, load_saved_model
from src.insights import generate_segment_profiles

class TestCustomerSegmentationPipeline(unittest.TestCase):

    def setUp(self):
        self.app = app
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()

        # Synthetic transactional test data
        self.sample_transactions = pd.DataFrame({
            'InvoiceNo': ['536365', '536365', 'C536366', '536367', '536368', '536369', '536370', '536371'],
            'StockCode': ['85123A', '71053', '85123A', '84879', '22728', '22727', '21730', '22900'],
            'Description': ['WHITE HANGING HEART', 'WHITE METAL LANTERN', 'CANCELLED', 'ASSORTED COLOUR BIRD', 'ALARM CLOCK', 'ALARM CLOCK', 'GLASS STAR', 'SET OF 3'],
            'Quantity': [6, 6, -1, 32, 6, 0, 12, 10], # Includes cancellation & 0 qty
            'InvoiceDate': ['2011-01-01 10:00:00', '2011-01-01 10:00:00', '2011-01-02 11:00:00', '2011-02-15 12:00:00', '2011-03-01 14:00:00', '2011-03-05 15:00:00', '2011-12-01 16:00:00', '2011-12-05 17:00:00'],
            'UnitPrice': [2.55, 3.39, 2.55, 1.69, 3.75, 4.25, 0.0, 5.0], # Includes 0.0 unit price
            'CustomerID': [17850, 17850, 17850, 13047, 12583, np.nan, 15100, 17850], # Includes null customer
            'Country': ['United Kingdom'] * 8
        })

    def test_preprocessing(self):
        """Test data cleaning: removing cancellations, invalid quantities, prices, null customers, and duplicates."""
        df_clean, stats = preprocess_data(self.sample_transactions)
        
        self.assertEqual(stats['initial_rows'], 8)
        self.assertNotIn('C536366', df_clean['InvoiceNo'].values) # Cancelled removed
        self.assertTrue((df_clean['Quantity'] > 0).all()) # Qty > 0
        self.assertTrue((df_clean['UnitPrice'] > 0).all()) # Price > 0
        self.assertFalse(df_clean['CustomerID'].isna().any()) # No null customer IDs
        self.assertIn('TotalPrice', df_clean.columns) # TotalPrice calculated
        self.assertGreater(stats['final_rows'], 0)

    def test_rfm_calculation(self):
        """Test RFM aggregation and log transformations."""
        df_clean, _ = preprocess_data(self.sample_transactions)
        rfm_df, summary = calculate_rfm(df_clean)

        self.assertIn('Recency', rfm_df.columns)
        self.assertIn('Frequency', rfm_df.columns)
        self.assertIn('Monetary', rfm_df.columns)
        self.assertIn('Recency_log', rfm_df.columns)
        self.assertIn('Frequency_log', rfm_df.columns)
        self.assertIn('Monetary_log', rfm_df.columns)
        self.assertGreater(summary['total_customers'], 0)
        self.assertTrue(all(rfm_df['Monetary'] > 0))

    def test_clustering_and_insights(self):
        """Test K-Means training, silhouette evaluation, and dynamic persona profiling."""
        # Use baseline dataset
        data_path = os.path.join(BASE_DIR, 'data', 'sample_test.csv')
        df_raw = pd.read_csv(data_path)
        df_clean, _ = preprocess_data(df_raw)
        rfm_df, _ = calculate_rfm(df_clean)

        eval_res = evaluate_clusters(rfm_df, k_range=range(2, 6))
        self.assertEqual(len(eval_res['k_values']), 4)
        self.assertEqual(len(eval_res['inertias']), 4)
        self.assertEqual(len(eval_res['silhouette_scores']), 4)

        clustered_df, kmeans, scaler, metadata = train_kmeans(rfm_df, n_clusters=3, models_dir=os.path.join(BASE_DIR, 'models'))
        self.assertIn('Cluster', clustered_df.columns)
        self.assertEqual(metadata['n_clusters'], 3)
        self.assertGreater(metadata['final_silhouette_score'], 0)

        kpis, profiles = generate_segment_profiles(clustered_df)
        self.assertEqual(len(profiles), 3)
        self.assertIn('total_customers', kpis)
        self.assertIn('segment_name', profiles[0])
        self.assertIn('characteristics', profiles[0])
        self.assertIn('strategy', profiles[0])

    def test_api_endpoints(self):
        """Test Flask REST API routes."""
        # 1. Dashboard UI
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)

        # 2. Dashboard Summary API
        res = self.client.get('/api/dashboard-summary')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn('kpis', data)

        # 3. Evaluation API
        res = self.client.get('/api/evaluation')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn('evaluation', data)

        # 4. Segments API
        res = self.client.get('/api/segments')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertGreater(len(data['profiles']), 0)

        # 5. Segment Detail API
        first_cluster_id = data['profiles'][0]['cluster_id']
        res = self.client.get(f'/api/segment/{first_cluster_id}')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn('profile', data)

        # 6. Customer Explorer API
        res = self.client.get('/api/customers?page=1&limit=10')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertEqual(len(data['customers']), 10)
        self.assertGreater(data['total'], 0)

        # 7. Scatter Data API
        res = self.client.get('/api/scatter-data')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'success')
        self.assertIn('points', data)

        # 8. CSV Download API
        res = self.client.get('/api/download')
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.content_type, 'text/csv; charset=utf-8')

if __name__ == '__main__':
    unittest.main()
