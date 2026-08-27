# SegmentIQ: AI Customer Segmentation Web Application

An end-to-end, machine-learning-powered customer analytics and segmentation web platform built with **Python (Flask)** on the backend and **HTML5, CSS3, and JavaScript (Chart.js)** on the frontend.

The application ingests transactional retail data, computes customer-level **Recency, Frequency, and Monetary (RFM)** features, optimizes and trains a **K-Means Clustering** model using mathematical evaluation (**Elbow Method** and **Silhouette Analysis**), dynamically generates explainable business personas (e.g., *Champions*, *Loyal Customers*, *At-Risk High Spenders*, *Potential Loyalists*), and serves interactive visualizations and customer intelligence dashboards.

---

## 1. Project Overview & Problem Statement

Modern e-commerce and retail businesses generate millions of transactional records. Treating all customers identically leads to suboptimal marketing spend, high churn rates, and lost revenue. 

**SegmentIQ** solves this problem by:
1. Transforming raw transaction logs into customer behavioral vectors via **RFM analysis**.
2. Handling severe right-skewness through mathematical transformations.
3. Automatically identifying natural behavioral cohorts using **K-Means clustering** with unsupervised cluster validation.
4. Converting abstract mathematical cluster centroids into **actionable business personas** and tailored marketing playbooks.
5. Providing an executive web interface for non-technical stakeholders to explore segments, search/filter customer records, upload custom transaction datasets, and export results for campaign targeting.

---

## 2. Dataset Information

The application is configured by default on the benchmark **UCI Machine Learning Repository – Online Retail Dataset**:
- **Source**: UCI Machine Learning Repository
- **URL**: [https://archive.ics.uci.edu/dataset/352/online+retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Time Period**: 01/12/2010 to 09/12/2011
- **Transactions**: 541,909 records across 4,372 unique customers from a UK-based registered online retailer.
- **Attributes**: `InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.

---

## 3. Machine Learning Methodology & Pipeline

```
Raw Transaction Data (541k records)
          │
          ▼
Data Cleaning & Quality Assurance
  • Missing CustomerID removal (135,080 rows)
  • Cancellation filtering (InvoiceNo starting with 'C') (8,905 rows)
  • Invalid UnitPrice (<= 0) & Quantity (<= 0) removal (40 rows)
  • Duplicate record deduplication (5,192 rows)
          │
          ▼
Customer-Level Aggregation (RFM Metrics)
  • Recency (R)   = Reference Date - Most Recent Purchase Date (days)
  • Frequency (F) = Count of Unique Invoices per Customer
  • Monetary (M)  = Sum of (Quantity * UnitPrice) per Customer
          │
          ▼
Data Transformation & Feature Scaling
  • Log Transformation: log1p(x) = ln(1 + x) to correct extreme right-skewness
    - Recency Skewness:   +1.25  ──►  -0.38
    - Frequency Skewness: +12.07 ──►  +1.21
    - Monetary Skewness:  +19.34 ──►  +0.40
  • Standard Scaling: StandardScaler(μ=0, σ=1)
          │
          ▼
Optimal K Evaluation (K = 2 .. 10)
  • Elbow Method: Within-Cluster Sum of Squares (Inertia)
  • Silhouette Score Analysis: Peak cluster cohesion & separation
          │
          ▼
K-Means Clustering & Artifact Persistence
  • KMeans(n_clusters=optimal_k, init='k-means++', n_init=10, random_state=42)
  • Serialization: joblib.dump(kmeans_model.pkl, scaler.pkl)
          │
          ▼
Dynamic Business Interpretation & Strategy Generation
  • Persona mapping based on empirical RFM rankings
  • Automated marketing playbook generation
          │
          ▼
Interactive Web Interface & REST APIs
```

---

## 4. Customer Personas & Statistical Characteristics

The segmentation engine dynamically interprets cluster statistics relative to overall customer population distributions:

| Segment Persona | Typical Recency | Typical Frequency | Typical Spend | Business Characteristics | Recommended Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Champions** | Very Low (~12 days) | Very High (~14 orders) | Very High (~$8,088) | Top 15-20% of customers generating >60% of total revenue. Highly engaged. | VIP Loyalty tiers, early access to product releases, referral incentives, premium concierge perks. |
| **At-Risk High Spenders** | Moderate-High (~72 days) | High (~4.1 orders) | High (~$1,802) | High-spending customers whose purchase recency has slipped. High churn risk. | Automated win-back campaigns, anniversary reactivation discounts, personalized check-in emails. |
| **Potential Loyalists** | Very Low (~18 days) | Moderate (~2.2 orders) | Moderate (~$557) | Recent shoppers with repeat purchase momentum and high conversion headroom. | Onboarding nurture sequences, category recommendations, 10% coupon valid for 30 days. |
| **Lost / Inactive Customers** | High (~182 days) | Low (~1.3 orders) | Low (~$341) | Dormant accounts with long inactivity and low lifetime value. | Seasonal clearance blasts, exclude from expensive paid ad channels to preserve marketing ROI. |

---

## 5. Technology Stack

- **Backend**:
  - Python 3.10+
  - Flask (REST API & Web Routing)
  - pandas & NumPy (Data manipulation & Vectorized RFM computation)
  - scikit-learn (StandardScaler, KMeans, Silhouette analysis)
  - joblib (Model serialization & caching)
  - openpyxl (Excel dataset handling)
- **Frontend**:
  - Semantic HTML5 & Modern CSS3 (Dark SaaS Design System, CSS Grid & Flexbox)
  - Modern ES6+ JavaScript (Fetch API, asynchronous state management)
  - Chart.js (Interactive canvas charts: Line, Bar, Doughnut, Radar, 2D Scatters)
  - FontAwesome 6 (Vector iconography)

---

## 6. Project Architecture

```
customer-segmentation/
├── app.py                     # Flask application & REST API endpoints
├── train_init.py              # ML pipeline initialization & standalone training runner
├── requirements.txt           # Python package dependencies
├── README.md                  # Comprehensive documentation
├── data/
│   ├── download_dataset.py    # UCI Online Retail downloader & converter
│   ├── online_retail.csv      # Primary 541k transactions dataset
│   └── sample_test.csv        # Lightweight sample for testing uploads
├── models/
│   ├── kmeans_model.pkl       # Serialized K-Means clustering model
│   ├── scaler.pkl             # Serialized StandardScaler
│   └── model_metadata.json    # Optimal K, inertia curves, and silhouette scores
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Data cleaning, null handling, and quality filters
│   ├── rfm.py                 # RFM aggregation and log transformation
│   ├── clustering.py          # Elbow/Silhouette evaluation and K-Means training
│   └── insights.py            # Dynamic persona naming and marketing strategy generator
├── templates/
│   └── index.html             # Executive analytics web dashboard
├── static/
│   ├── css/
│   │   └── style.css          # Design system, glassmorphism, responsive styles
│   └── js/
│       ├── dashboard.js       # App state, table search/filter/sort/pagination, modals
│       └── charts.js          # Chart.js visualization engine
└── outputs/
    ├── segmented_customers.csv# Exported customer-level segmentation results
    └── cluster_summary.json   # Exported cluster summary profiles & metadata
```

---

## 7. Installation & Setup Instructions

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Step 1: Clone or Navigate to Project Directory
```bash
cd customer-segmentation
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS / Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Dataset & Train Initial Model
```bash
python data/download_dataset.py
python train_init.py
```

### Step 5: Launch the Web Application
```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 8. REST API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the web dashboard interface. |
| `GET` | `/api/dashboard-summary` | Returns top-level KPI metrics, active model status, and preprocessing stats. |
| `GET` | `/api/evaluation` | Returns Elbow curve data (K=2..10), Silhouette score comparisons, and optimal K. |
| `GET` | `/api/segments` | Returns detailed list of all segment personas, RFM metrics, and marketing strategies. |
| `GET` | `/api/segment/<cluster_id>` | Returns deep-dive statistics and top customer samples for a specific cluster. |
| `GET` | `/api/customers` | Returns paginated, searchable, sorted, and filtered customer records. Supports `?page=1&limit=25&search=17850&segment=Champions&sort_by=Monetary&sort_dir=desc`. |
| `GET` | `/api/scatter-data` | Returns sample points for 2D/3D behavioral scatter plots. |
| `POST` | `/api/upload` | Uploads a CSV/Excel dataset, validates required columns, and returns dataset preview. |
| `POST` | `/api/segment` | Executes the complete ML pipeline on the current dataset with optional `{ "n_clusters": 4 }`. |
| `GET` | `/api/download` | Downloads the segmented customer dataset as a CSV file. |
| `POST` | `/api/reset-default` | Restores baseline UCI Online Retail dataset and default segmentation. |

---

## 9. Key Features & User Interface

1. **Executive Dashboard**:
   - 5 KPI stat cards: Total Customers, Average Customer Spend, Average Purchase Frequency, Most Valuable Segment, and At-Risk Customer Count.
   - Interactive Doughnut Charts displaying Customer Volume Share and Revenue Contribution.
   - Segment behavioral comparison summary table.

2. **ML Evaluation & Optimization**:
   - Interactive **Elbow Curve (Inertia vs K)** highlighting the optimal inflection point.
   - **Silhouette Score Comparison Bar Chart** for K = 2 through K = 10.
   - Skewness impact cards demonstrating normalization effects.

3. **Customer Personas & Playbooks**:
   - Detailed persona profile cards with average Recency, Frequency, and Monetary values.
   - Business characteristics and tactical marketing playbooks.
   - Clickable **Inspect** button opening a deep-dive modal with top customer samples.

4. **RFM Multi-Dimensional Visualizations**:
   - Recency vs. Frequency 2D Scatter Plot.
   - Frequency vs. Monetary 2D Scatter Plot.
   - Recency vs. Monetary 2D Scatter Plot.
   - Normalized RFM Behavioral Radar Chart.

5. **Customer Data Explorer**:
   - Real-time search by Customer ID.
   - Filtering by Segment dropdown.
   - Multi-column sorting (Customer ID, Recency, Frequency, Monetary, Cluster).
   - Dynamic pagination with selectable page sizes (15, 25, 50, 100).
   - One-click CSV export button.

6. **Data Ingestion & Re-training**:
   - Drag-and-drop CSV / Excel file upload zone.
   - Schema validation with clear error messages.
   - Data preview table showing top rows.
   - Automated preprocessing pipeline rules display with removal counters.
   - Custom cluster count selector (K = 2 to 8 or Auto-Optimal).

---

## 10. Limitations & Future Improvements

- **Hierarchical Clustering & DBSCAN**: Integrate density-based algorithms to discover irregularly shaped customer segments.
- **Customer Lifetime Value (CLV) Forecasting**: Combine RFM with BG/NBD and Gamma-Gamma probabilistic models to forecast future purchasing frequency and expected financial value.
- **Automated CRM Webhooks**: Connect segmentation outputs directly to marketing automation tools (e.g. Klaviyo, HubSpot, Braze) for instant campaign dispatch.
- **Time-Series Cohort Tracking**: Track customer segment migration over time (e.g. how many *Champions* degraded to *At-Risk* over 90 days).
