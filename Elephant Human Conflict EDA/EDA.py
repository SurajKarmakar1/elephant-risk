#!/usr/bin/env python3
"""
=============================================================
GEO-TEMPORAL RISK ASSESSMENT - HEC Data EDA Pipeline
Kaziranga Region, Assam
=============================================================
Covers: Excel→CSV conversion, Data Cleaning, Statistical Analysis,
Spatial Analytics, Temporal Analysis, Nearby Area Detection,
Clustering, Density Estimation, and Visualization.
=============================================================
"""

# ============================================================
# SECTION 0: INSTALL & IMPORT LIBRARIES
# ============================================================
# pip install pandas numpy openpyxl scipy scikit-learn matplotlib seaborn folium geopandas shapely haversine

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KernelDensity
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import json

print("=" * 60)
print("  HEC DATA - COMPREHENSIVE EDA PIPELINE")
print("  Kaziranga Region, Assam")
print("=" * 60)


# ============================================================
# SECTION 1: EXCEL TO CSV CONVERSION
# ============================================================
def excel_to_csv(excel_path, csv_path, sheet_name=0):
    """Convert Excel file to CSV."""
    print("\n" + "=" * 60)
    print("  STEP 1: EXCEL → CSV CONVERSION")
    print("=" * 60)
    
    if os.path.exists(excel_path):
        df = pd.read_excel(excel_path, sheet_name=sheet_name)
        df.to_csv(csv_path, index=False)
        print(f"✅ Converted: {excel_path} → {csv_path}")
        print(f"   Rows: {len(df)}, Columns: {len(df.columns)}")
        return df
    else:
        print(f"⚠️  Excel file not found: {excel_path}")
        print("   Loading CSV directly instead...")
        return None


# ============================================================
# SECTION 2: LOAD DATA
# ============================================================
def load_data(csv_path):
    """Load the CSV file."""
    print("\n" + "=" * 60)
    print("  STEP 2: LOADING DATA")
    print("=" * 60)
    
    df = pd.read_csv(csv_path)
    print(f"✅ Data loaded: {csv_path}")
    print(f"   Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"   File size: {os.path.getsize(csv_path) / 1024:.2f} KB")
    return df


# ============================================================
# SECTION 3: BASIC DATA INSPECTION
# ============================================================
def basic_inspection(df):
    """Basic data info and structure."""
    print("\n" + "=" * 60)
    print("  STEP 3: BASIC DATA INSPECTION")
    print("=" * 60)
    
    print(f"\n📋 DataFrame Info:")
    print(f"   Total Rows: {df.shape[0]}")
    print(f"   Total Columns: {df.shape[1]}")
    print(f"   Column Names: {list(df.columns)}")
    
    print(f"\n📋 Data Types:")
    for col in df.columns:
        print(f"   {col:20s} → {df[col].dtype}")
    
    print(f"\n📋 First 10 Rows:")
    print(df.head(10).to_string(index=False))
    
    print(f"\n📋 Last 5 Rows:")
    print(df.tail(5).to_string(index=False))
    
    print(f"\n📋 Random Sample (5 rows):")
    print(df.sample(min(5, len(df))).to_string(index=False))
    
    return df


# ============================================================
# SECTION 4: MISSING VALUE ANALYSIS
# ============================================================
def missing_value_analysis(df):
    """Comprehensive missing value analysis."""
    print("\n" + "=" * 60)
    print("  STEP 4: MISSING VALUE ANALYSIS")
    print("=" * 60)
    
    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Missing_Count': missing,
        'Missing_Percentage': missing_pct.round(2),
        'Data_Type': df.dtypes
    })
    
    print(f"\n📊 Missing Values Summary:")
    print(missing_df.to_string())
    
    total_missing = df.isnull().sum().sum()
    total_cells = df.shape[0] * df.shape[1]
    print(f"\n   Total Missing Cells: {total_missing} / {total_cells}")
    print(f"   Overall Missing %: {(total_missing/total_cells)*100:.4f}%")
    
    # Rows with any missing value
    rows_with_missing = df.isnull().any(axis=1).sum()
    print(f"   Rows with at least 1 missing value: {rows_with_missing}")
    
    # Check for empty strings
    print(f"\n📊 Empty String Check:")
    for col in df.select_dtypes(include=['object']).columns:
        empty_count = (df[col].astype(str).str.strip() == '').sum()
        if empty_count > 0:
            print(f"   {col}: {empty_count} empty strings")
    
    return missing_df


# ============================================================
# SECTION 5: DATA CLEANING & VALIDATION
# ============================================================
def data_cleaning(df):
    """Clean and validate the data based on project requirements."""
    print("\n" + "=" * 60)
    print("  STEP 5: DATA CLEANING & VALIDATION")
    print("=" * 60)
    
    df_clean = df.copy()
    
    # --- 5a: Check for (0,0) coordinates ---
    zero_coords = df_clean[(df_clean['latitudeDD'] == 0) & (df_clean['LongitudeD'] == 0)]
    print(f"\n🚫 Invalid Coordinates (0,0): {len(zero_coords)} records")
    if len(zero_coords) > 0:
        print("   → Removing these records")
        df_clean = df_clean[~((df_clean['latitudeDD'] == 0) & (df_clean['LongitudeD'] == 0))]
    
    # --- 5b: Check for impossible coordinate values ---
    # Kaziranga region approx bounds: Lat 26.4-27.1, Lon 92.3-93.5
    KAZIRANGA_BOUNDS = {
        'lat_min': 26.0, 'lat_max': 27.5,
        'lon_min': 92.0, 'lon_max': 94.0
    }
    
    invalid_lat = df_clean[(df_clean['latitudeDD'] < KAZIRANGA_BOUNDS['lat_min']) | 
                           (df_clean['latitudeDD'] > KAZIRANGA_BOUNDS['lat_max'])]
    invalid_lon = df_clean[(df_clean['LongitudeD'] < KAZIRANGA_BOUNDS['lon_min']) | 
                           (df_clean['LongitudeD'] > KAZIRANGA_BOUNDS['lon_max'])]
    
    print(f"\n🚫 Invalid Latitude (outside {KAZIRANGA_BOUNDS['lat_min']}-{KAZIRANGA_BOUNDS['lat_max']}): {len(invalid_lat)}")
    print(f"🚫 Invalid Longitude (outside {KAZIRANGA_BOUNDS['lon_min']}-{KAZIRANGA_BOUNDS['lon_max']}): {len(invalid_lon)}")
    
    # Show specific anomalies
    anomalies = df_clean[(df_clean['latitudeDD'] < KAZIRANGA_BOUNDS['lat_min']) | 
                         (df_clean['latitudeDD'] > KAZIRANGA_BOUNDS['lat_max']) |
                         (df_clean['LongitudeD'] < KAZIRANGA_BOUNDS['lon_min']) | 
                         (df_clean['LongitudeD'] > KAZIRANGA_BOUNDS['lon_max'])]
    if len(anomalies) > 0:
        print(f"\n   Anomalous records:")
        print(anomalies.head(10).to_string(index=False))
    
    # --- 5c: Check for typo values (like 92975400) ---
    typo_check = df_clean[df_clean['LongitudeD'] > 180]
    if len(typo_check) > 0:
        print(f"\n🚫 Longitude values > 180 (likely typos): {len(typo_check)}")
        print(typo_check.to_string(index=False))
    
    # --- 5d: Year validation ---
    print(f"\n📅 Year Validation:")
    print(f"   Year range: {df_clean['Year'].min()} - {df_clean['Year'].max()}")
    year_counts = df_clean['Year'].value_counts().sort_index()
    print(f"\n   Year-wise record counts:")
    for year, count in year_counts.items():
        bar = '█' * int(count / year_counts.max() * 40)
        print(f"   {int(year):4d}: {count:5d} {bar}")
    
    # Years with no data (gaps)
    all_years = set(range(int(df_clean['Year'].min()), int(df_clean['Year'].max()) + 1))
    present_years = set(df_clean['Year'].dropna().astype(int).unique())
    missing_years = sorted(all_years - present_years)
    if missing_years:
        print(f"\n   ⚠️  Years with NO data: {missing_years}")
    
    # --- 5e: Remove invalid records for clean analysis ---
    df_valid = df_clean[
        (df_clean['latitudeDD'] >= KAZIRANGA_BOUNDS['lat_min']) & 
        (df_clean['latitudeDD'] <= KAZIRANGA_BOUNDS['lat_max']) &
        (df_clean['LongitudeD'] >= KAZIRANGA_BOUNDS['lon_min']) & 
        (df_clean['LongitudeD'] <= KAZIRANGA_BOUNDS['lon_max']) &
        (df_clean['Year'].notna())
    ].copy()
    
    print(f"\n✅ After cleaning:")
    print(f"   Original records: {len(df)}")
    print(f"   Valid records: {len(df_valid)}")
    print(f"   Removed: {len(df) - len(df_valid)} ({((len(df)-len(df_valid))/len(df))*100:.2f}%)")
    
    return df_valid, df_clean


# ============================================================
# SECTION 6: DUPLICATE ANALYSIS
# ============================================================
def duplicate_analysis(df):
    """Analyze duplicate records."""
    print("\n" + "=" * 60)
    print("  STEP 6: DUPLICATE ANALYSIS")
    print("=" * 60)
    
    # Exact duplicates
    exact_dupes = df.duplicated().sum()
    print(f"\n📋 Exact duplicate rows: {exact_dupes}")
    
    # Duplicate coordinates (same lat, lon)
    coord_dupes = df.duplicated(subset=['latitudeDD', 'LongitudeD']).sum()
    print(f"📋 Duplicate coordinates (same lat+lon): {coord_dupes}")
    
    # Duplicate coordinates + year
    coord_year_dupes = df.duplicated(subset=['latitudeDD', 'LongitudeD', 'Year']).sum()
    print(f"📋 Duplicate (lat+lon+year): {coord_year_dupes}")
    
    # Most repeated locations
    print(f"\n📍 Top 15 Most Repeated Locations:")
    location_counts = df.groupby(['latitudeDD', 'LongitudeD']).size().reset_index(name='count')
    location_counts = location_counts.sort_values('count', ascending=False)
    print(location_counts.head(15).to_string(index=False))
    
    # Distribution of repeat counts
    print(f"\n📊 Location Repeat Distribution:")
    repeat_dist = location_counts['count'].value_counts().sort_index()
    for repeats, num_locations in repeat_dist.head(10).items():
        print(f"   Locations appearing {repeats}x: {num_locations}")
    
    print(f"\n   Unique locations: {len(location_counts)}")
    print(f"   Locations appearing only once: {(location_counts['count'] == 1).sum()}")
    print(f"   Locations appearing >5 times: {(location_counts['count'] > 5).sum()}")
    print(f"   Locations appearing >10 times: {(location_counts['count'] > 10).sum()}")
    
    return location_counts


# ============================================================
# SECTION 7: LATITUDE STATISTICS
# ============================================================
def latitude_statistics(df):
    """Comprehensive latitude statistics."""
    print("\n" + "=" * 60)
    print("  STEP 7: LATITUDE STATISTICS")
    print("=" * 60)
    
    lat = df['latitudeDD'].dropna()
    
    print(f"\n📊 Descriptive Statistics:")
    print(f"   Count:          {len(lat)}")
    print(f"   Mean:           {lat.mean():.6f}")
    print(f"   Median:         {lat.median():.6f}")
    print(f"   Mode:           {lat.mode().values[0]:.6f}")
    print(f"   Std Dev:        {lat.std():.6f}")
    print(f"   Variance:       {lat.var():.6f}")
    print(f"   Min:            {lat.min():.6f}")
    print(f"   Max:            {lat.max():.6f}")
    print(f"   Range:          {lat.max() - lat.min():.6f}")
    print(f"   IQR:            {lat.quantile(0.75) - lat.quantile(0.25):.6f}")
    print(f"   Skewness:       {lat.skew():.6f}")
    print(f"   Kurtosis:       {lat.kurtosis():.6f}")
    
    print(f"\n📊 Percentiles:")
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    for p in percentiles:
        print(f"   P{p:2d}: {lat.quantile(p/100):.6f}")
    
    print(f"\n📊 Distribution Tests:")
    # Shapiro-Wilk test (normality) - on sample if too large
    sample = lat.sample(min(5000, len(lat)))
    stat_sw, p_sw = stats.shapiro(sample)
    print(f"   Shapiro-Wilk: stat={stat_sw:.4f}, p={p_sw:.2e}")
    
    # Anderson-Darling test
    result_ad = stats.anderson(sample, dist='norm')
    print(f"   Anderson-Darling: stat={result_ad.statistic:.4f}")
    
    # Confidence Interval (95%)
    ci = stats.t.interval(0.95, len(lat)-1, loc=lat.mean(), scale=stats.sem(lat))
    print(f"\n   95% Confidence Interval: [{ci[0]:.6f}, {ci[1]:.6f}]")
    
    # Geographic interpretation
    lat_range_km = (lat.max() - lat.min()) * 111.32  # 1 degree lat ≈ 111.32 km
    print(f"\n🌍 Geographic Spread:")
    print(f"   North-South extent: ~{lat_range_km:.2f} km")
    print(f"   Center latitude: {lat.mean():.6f}")
    
    return lat


# ============================================================
# SECTION 8: LONGITUDE STATISTICS
# ============================================================
def longitude_statistics(df):
    """Comprehensive longitude statistics."""
    print("\n" + "=" * 60)
    print("  STEP 8: LONGITUDE STATISTICS")
    print("=" * 60)
    
    lon = df['LongitudeD'].dropna()
    
    print(f"\n📊 Descriptive Statistics:")
    print(f"   Count:          {len(lon)}")
    print(f"   Mean:           {lon.mean():.6f}")
    print(f"   Median:         {lon.median():.6f}")
    print(f"   Mode:           {lon.mode().values[0]:.6f}")
    print(f"   Std Dev:        {lon.std():.6f}")
    print(f"   Variance:       {lon.var():.6f}")
    print(f"   Min:            {lon.min():.6f}")
    print(f"   Max:            {lon.max():.6f}")
    print(f"   Range:          {lon.max() - lon.min():.6f}")
    print(f"   IQR:            {lon.quantile(0.75) - lon.quantile(0.25):.6f}")
    print(f"   Skewness:       {lon.skew():.6f}")
    print(f"   Kurtosis:       {lon.kurtosis():.6f}")
    
    print(f"\n📊 Percentiles:")
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    for p in percentiles:
        print(f"   P{p:2d}: {lon.quantile(p/100):.6f}")
    
    print(f"\n📊 Distribution Tests:")
    sample = lon.sample(min(5000, len(lon)))
    stat_sw, p_sw = stats.shapiro(sample)
    print(f"   Shapiro-Wilk: stat={stat_sw:.4f}, p={p_sw:.2e}")
    
    ci = stats.t.interval(0.95, len(lon)-1, loc=lon.mean(), scale=stats.sem(lon))
    print(f"\n   95% Confidence Interval: [{ci[0]:.6f}, {ci[1]:.6f}]")
    
    # Geographic interpretation
    mean_lat = df['latitudeDD'].mean()
    lon_range_km = (lon.max() - lon.min()) * 111.32 * np.cos(np.radians(mean_lat))
    print(f"\n🌍 Geographic Spread:")
    print(f"   East-West extent: ~{lon_range_km:.2f} km")
    print(f"   Center longitude: {lon.mean():.6f}")
    
    return lon


# ============================================================
# SECTION 9: YEAR / TEMPORAL STATISTICS
# ============================================================
def temporal_statistics(df):
    """Year-wise temporal analysis."""
    print("\n" + "=" * 60)
    print("  STEP 9: TEMPORAL (YEAR) STATISTICS")
    print("=" * 60)
    
    year = df['Year'].dropna().astype(int)
    
    print(f"\n📊 Year Statistics:")
    print(f"   Total Records:  {len(year)}")
    print(f"   Year Range:     {year.min()} - {year.max()}")
    print(f"   Span:           {year.max() - year.min()} years")
    print(f"   Unique Years:   {year.nunique()}")
    print(f"   Mean Year:      {year.mean():.2f}")
    print(f"   Median Year:    {year.median():.1f}")
    print(f"   Mode Year:      {year.mode().values[0]}")
    
    print(f"\n📊 Year-wise Distribution:")
    year_counts = year.value_counts().sort_index()
    print(f"   {'Year':<6}{'Count':<8}{'%':<8}{'Cumulative%':<12}{'Bar'}")
    print(f"   {'-'*60}")
    cumulative = 0
    for yr, cnt in year_counts.items():
        pct = (cnt / len(year)) * 100
        cumulative += pct
        bar = '█' * int(cnt / year_counts.max() * 30)
        print(f"   {yr:<6}{cnt:<8}{pct:<8.2f}{cumulative:<12.2f}{bar}")
    
    print(f"\n📊 Yearly Statistics:")
    print(f"   Mean incidents/year: {year_counts.mean():.2f}")
    print(f"   Median incidents/year: {year_counts.median():.2f}")
    print(f"   Std Dev incidents/year: {year_counts.std():.2f}")
    print(f"   Max incidents in a year: {year_counts.max()} ({year_counts.idxmax()})")
    print(f"   Min incidents in a year: {year_counts.min()} ({year_counts.idxmin()})")
    print(f"   CV (Coefficient of Variation): {(year_counts.std()/year_counts.mean())*100:.2f}%")
    
    # Period analysis
    print(f"\n📊 Period-wise Analysis:")
    periods = {
        '2004-2010': (2004, 2010),
        '2011-2017': (2011, 2017),
        '2018-2024': (2018, 2024)
    }
    for period_name, (start, end) in periods.items():
        mask = (year >= start) & (year <= end)
        count = mask.sum()
        print(f"   {period_name}: {count} records ({(count/len(year))*100:.1f}%)")
    
    # Year-over-year change
    print(f"\n📊 Year-over-Year Change:")
    for i in range(1, len(year_counts)):
        prev_yr, prev_cnt = year_counts.index[i-1], year_counts.values[i-1]
        curr_yr, curr_cnt = year_counts.index[i], year_counts.values[i]
        change = ((curr_cnt - prev_cnt) / prev_cnt) * 100 if prev_cnt > 0 else 0
        arrow = '↑' if change > 0 else '↓' if change < 0 else '→'
        print(f"   {prev_yr}→{curr_yr}: {change:+.1f}% {arrow}")
    
    # Trend detection
    x = np.arange(len(year_counts))
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, year_counts.values)
    print(f"\n📈 Linear Trend:")
    print(f"   Slope: {slope:.2f} incidents/year")
    print(f"   R²: {r_value**2:.4f}")
    print(f"   P-value: {p_value:.4f}")
    print(f"   Trend: {'Increasing' if slope > 0 else 'Decreasing'}")
    
    return year_counts


# ============================================================
# SECTION 10: SPATIAL STATISTICS
# ============================================================
def spatial_statistics(df):
    """Spatial distribution analysis."""
    print("\n" + "=" * 60)
    print("  STEP 10: SPATIAL STATISTICS")
    print("=" * 60)
    
    lat = df['latitudeDD'].dropna()
    lon = df['LongitudeD'].dropna()
    
    # Centroid
    centroid_lat = lat.mean()
    centroid_lon = lon.mean()
    print(f"\n📍 Centroid (Center of Mass):")
    print(f"   Latitude:  {centroid_lat:.6f}")
    print(f"   Longitude: {centroid_lon:.6f}")
    
    # Bounding Box
    print(f"\n📦 Bounding Box:")
    print(f"   North: {lat.max():.6f}")
    print(f"   South: {lat.min():.6f}")
    print(f"   East:  {lon.max():.6f}")
    print(f"   West:  {lon.min():.6f}")
    
    # Area estimation
    lat_span_km = (lat.max() - lat.min()) * 111.32
    lon_span_km = (lon.max() - lon.min()) * 111.32 * np.cos(np.radians(centroid_lat))
    approx_area = lat_span_km * lon_span_km
    print(f"\n📐 Spatial Extent:")
    print(f"   N-S span: {lat_span_km:.2f} km")
    print(f"   E-W span: {lon_span_km:.2f} km")
    print(f"   Approx bounding area: {approx_area:.2f} km²")
    
    # Standard distance (spatial spread)
    std_dist = np.sqrt(((lat - centroid_lat)**2 + (lon - centroid_lon)**2).mean()) * 111.32
    print(f"\n📏 Standard Distance (Spatial Spread): {std_dist:.2f} km")
    
    # Mean center vs Median center
    print(f"\n📍 Mean Center vs Median Center:")
    print(f"   Mean:   ({lat.mean():.6f}, {lon.mean():.6f})")
    print(f"   Median: ({lat.median():.6f}, {lon.median():.6f})")
    
    # Spatial autocorrelation indicator (Moran's I approximation)
    print(f"\n📊 Spatial Distribution Pattern:")
    # Using nearest neighbor analysis
    coords = np.column_stack([lat.values, lon.values])
    # Sample for computation if too large
    sample_size = min(2000, len(coords))
    sample_indices = np.random.choice(len(coords), sample_size, replace=False)
    coords_sample = coords[sample_indices]
    
    # Calculate nearest neighbor distances
    from scipy.spatial import cKDTree
    tree = cKDTree(coords_sample)
    distances, _ = tree.query(coords_sample, k=2)  # k=2 because first is self
    nn_distances = distances[:, 1]  # nearest neighbor distance
    
    print(f"   Nearest Neighbor Analysis (on {sample_size} sample points):")
    print(f"   Mean NN distance: {nn_distances.mean()*111.32:.4f} km")
    print(f"   Median NN distance: {np.median(nn_distances)*111.32:.4f} km")
    print(f"   Min NN distance: {nn_distances.min()*111.32:.6f} km")
    print(f"   Max NN distance: {nn_distances.max()*111.32:.4f} km")
    
    # Observed/Expected ratio for clustering
    n = sample_size
    density = n / approx_area
    expected_nn = 1 / (2 * np.sqrt(density))
    observed_nn = nn_distances.mean() * 111.32
    nn_ratio = observed_nn / expected_nn if expected_nn > 0 else 0
    
    print(f"\n   NN Ratio (Observed/Expected): {nn_ratio:.4f}")
    if nn_ratio < 1:
        print(f"   Pattern: CLUSTERED (ratio < 1)")
    elif nn_ratio > 1:
        print(f"   Pattern: DISPERSED (ratio > 1)")
    else:
        print(f"   Pattern: RANDOM (ratio ≈ 1)")
    
    return centroid_lat, centroid_lon


# ============================================================
# SECTION 11: NEARBY AREA / PROXIMITY ANALYSIS
# ============================================================
def nearby_area_analysis(df, radius_km=1.0):
    """Analyze nearby areas and hotspots."""
    print("\n" + "=" * 60)
    print(f"  STEP 11: NEARBY AREA ANALYSIS (Radius: {radius_km} km)")
    print("=" * 60)
    
    lat = df['latitudeDD'].values
    lon = df['LongitudeD'].values
    
    # Convert radius to degrees (approximate)
    radius_deg = radius_km / 111.32
    
    # Grid-based density analysis (1km x 1km grid)
    grid_size = 0.009  # approximately 1km in degrees
    
    df_grid = df.copy()
    df_grid['grid_lat'] = (df_grid['latitudeDD'] / grid_size).astype(int) * grid_size
    df_grid['grid_lon'] = (df_grid['LongitudeD'] / grid_size).astype(int) * grid_size
    df_grid['grid_id'] = df_grid['grid_lat'].astype(str) + '_' + df_grid['grid_lon'].astype(str)
    
    grid_counts = df_grid.groupby('grid_id').agg(
        count=('grid_id', 'size'),
        lat_mean=('latitudeDD', 'mean'),
        lon_mean=('LongitudeD', 'mean'),
        year_min=('Year', 'min'),
        year_max=('Year', 'max'),
        unique_years=('Year', 'nunique')
    ).reset_index().sort_values('count', ascending=False)
    
    print(f"\n📊 Grid Analysis (1km × 1km):")
    print(f"   Total grid cells with incidents: {len(grid_counts)}")
    print(f"   Mean incidents per cell: {grid_counts['count'].mean():.2f}")
    print(f"   Max incidents in one cell: {grid_counts['count'].max()}")
    print(f"   Cells with >10 incidents: {(grid_counts['count'] > 10).sum()}")
    print(f"   Cells with >20 incidents: {(grid_counts['count'] > 20).sum()}")
    print(f"   Cells with >50 incidents: {(grid_counts['count'] > 50).sum()}")
    
    print(f"\n🔥 Top 20 Hotspot Grid Cells:")
    print(f"   {'Grid ID':<30}{'Count':<8}{'Lat':<12}{'Lon':<12}{'Years'}")
    print(f"   {'-'*72}")
    for _, row in grid_counts.head(20).iterrows():
        print(f"   {row['grid_id']:<30}{row['count']:<8}{row['lat_mean']:<12.4f}"
              f"{row['lon_mean']:<12.4f}{int(row['year_min'])}-{int(row['year_max'])}")
    
    # Nearby point analysis for each point
    print(f"\n📊 Proximity Analysis:")
    print(f"   For each point, counting neighbors within {radius_km} km...")
    
    # Use sampling for large datasets
    sample_size = min(1000, len(df))
    sample_idx = np.random.choice(len(df), sample_size, replace=False)
    
    neighbor_counts = []
    for idx in sample_idx:
        lat_diff = np.abs(lat - lat[idx])
        lon_diff = np.abs(lon - lon[idx])
        # Approximate distance
        dist_approx = np.sqrt(lat_diff**2 + lon_diff**2) * 111.32
        neighbors = np.sum(dist_approx <= radius_km) - 1  # exclude self
        neighbor_counts.append(neighbors)
    
    neighbor_counts = np.array(neighbor_counts)
    print(f"   Sample size: {sample_size}")
    print(f"   Mean neighbors within {radius_km}km: {neighbor_counts.mean():.2f}")
    print(f"   Median neighbors: {np.median(neighbor_counts):.2f}")
    print(f"   Max neighbors: {neighbor_counts.max()}")
    print(f"   Points with 0 neighbors: {(neighbor_counts == 0).sum()}")
    print(f"   Points with >10 neighbors: {(neighbor_counts > 10).sum()}")
    print(f"   Points with >50 neighbors: {(neighbor_counts > 50).sum()}")
    
    return grid_counts


# ============================================================
# SECTION 12: CLUSTERING ANALYSIS (DBSCAN)
# ============================================================
def clustering_analysis(df, eps_km=1.0, min_samples=5):
    """DBSCAN clustering to find natural clusters."""
    print("\n" + "=" * 60)
    print(f"  STEP 12: DBSCAN CLUSTERING (eps={eps_km}km, min_samples={min_samples})")
    print("=" * 60)
    
    coords = df[['latitudeDD', 'LongitudeD']].values
    
    # Convert eps to radians for haversine
    eps_rad = eps_km / 6371.0  # Earth radius in km
    
    # Convert to radians
    coords_rad = np.radians(coords)
    
    # DBSCAN with haversine distance
    dbscan = DBSCAN(eps=eps_rad, min_samples=min_samples, metric='haversine')
    labels = dbscan.fit_predict(coords_rad)
    
    df_clustered = df.copy()
    df_clustered['cluster'] = labels
    
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    
    print(f"\n📊 Clustering Results:")
    print(f"   Number of clusters found: {n_clusters}")
    print(f"   Noise points (unclustered): {n_noise} ({(n_noise/len(labels))*100:.1f}%)")
    print(f"   Clustered points: {len(labels)-n_noise} ({((len(labels)-n_noise)/len(labels))*100:.1f}%)")
    
    if n_clusters > 0:
        print(f"\n📊 Cluster Details:")
        print(f"   {'Cluster':<10}{'Size':<8}{'%':<8}{'Center Lat':<14}{'Center Lon':<14}{'Year Range'}")
        print(f"   {'-'*70}")
        
        cluster_stats = []
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            mask = labels == cluster_id
            size = mask.sum()
            center_lat = coords[mask, 0].mean()
            center_lon = coords[mask, 1].mean()
            year_min = df.loc[mask, 'Year'].min()
            year_max = df.loc[mask, 'Year'].max()
            pct = (size / len(labels)) * 100
            
            print(f"   {cluster_id:<10}{size:<8}{pct:<8.1f}{center_lat:<14.5f}"
                  f"{center_lon:<14.5f}{int(year_min)}-{int(year_max)}")
            
            cluster_stats.append({
                'cluster': cluster_id,
                'size': size,
                'center_lat': center_lat,
                'center_lon': center_lon
            })
    
    return df_clustered, n_clusters, n_noise


# ============================================================
# SECTION 13: DENSITY ANALYSIS (KDE)
# ============================================================
def density_analysis(df):
    """Kernel Density Estimation."""
    print("\n" + "=" * 60)
    print("  STEP 13: DENSITY ANALYSIS (KDE)")
    print("=" * 60)
    
    coords = df[['latitudeDD', 'LongitudeD']].values
    
    # KDE
    kde = KernelDensity(bandwidth=0.01, metric='haversine')
    kde.fit(np.radians(coords))
    
    # Create evaluation grid
    lat_grid = np.linspace(df['latitudeDD'].min(), df['latitudeDD'].max(), 50)
    lon_grid = np.linspace(df['LongitudeD'].min(), df['LongitudeD'].max(), 50)
    lat_mesh, lon_mesh = np.meshgrid(lat_grid, lon_grid)
    grid_points = np.column_stack([lat_mesh.ravel(), lon_mesh.ravel()])
    
    # Evaluate density
    log_density = kde.score_samples(np.radians(grid_points))
    density = np.exp(log_density).reshape(lat_mesh.shape)
    
    print(f"\n📊 KDE Results:")
    print(f"   Grid size: {lat_grid.shape[0]} × {lon_grid.shape[0]}")
    print(f"   Max density: {density.max():.4f}")
    print(f"   Min density: {density.min():.6f}")
    print(f"   Mean density: {density.mean():.6f}")
    
    # Find top density locations
    top_indices = np.unravel_index(np.argsort(density.ravel())[-10:], density.shape)
    print(f"\n🔥 Top 10 Highest Density Locations:")
    for i, (li, lj) in enumerate(zip(top_indices[0], top_indices[1])):
        print(f"   {i+1}. Lat: {lat_mesh[li, lj]:.4f}, Lon: {lon_mesh[li, lj]:.4f}, "
              f"Density: {density[li, lj]:.4f}")
    
    return density, lat_mesh, lon_mesh


# ============================================================
# SECTION 14: CORRELATION & RELATIONSHIP ANALYSIS
# ============================================================
def correlation_analysis(df):
    """Analyze relationships between variables."""
    print("\n" + "=" * 60)
    print("  STEP 14: CORRELATION ANALYSIS")
    print("=" * 60)
    
    numeric_cols = ['latitudeDD', 'LongitudeD', 'Year']
    corr_matrix = df[numeric_cols].corr()
    
    print(f"\n📊 Correlation Matrix:")
    print(corr_matrix.round(4).to_string())
    
    print(f"\n📊 Key Correlations:")
    print(f"   Lat vs Lon: {corr_matrix.loc['latitudeDD', 'LongitudeD']:.4f}")
    print(f"   Lat vs Year: {corr_matrix.loc['latitudeDD', 'Year']:.4f}")
    print(f"   Lon vs Year: {corr_matrix.loc['LongitudeD', 'Year']:.4f}")
    
    # Interpret correlations
    lat_lon_corr = corr_matrix.loc['latitudeDD', 'LongitudeD']
    if abs(lat_lon_corr) > 0.7:
        print(f"\n   ⚠️  Strong spatial correlation - incidents follow a linear feature")
    elif abs(lat_lon_corr) > 0.3:
        print(f"\n   📍 Moderate spatial correlation - some directional pattern")
    else:
        print(f"\n   📍 Weak spatial correlation - incidents spread in all directions")
    
    return corr_matrix


# ============================================================
# SECTION 15: SOURCE-WISE ANALYSIS
# ============================================================
def source_analysis(df):
    """Analyze by HEC_Source."""
    print("\n" + "=" * 60)
    print("  STEP 15: DATA SOURCE ANALYSIS")
    print("=" * 60)
    
    if 'HEC_Source' in df.columns:
        source_counts = df['HEC_Source'].value_counts()
        print(f"\n📊 Source Distribution:")
        for source, count in source_counts.items():
            print(f"   {source}: {count} records ({(count/len(df))*100:.1f}%)")
        
        # Source-wise year range
        print(f"\n📊 Source-wise Year Coverage:")
        for source in df['HEC_Source'].unique():
            subset = df[df['HEC_Source'] == source]
            print(f"   {source}: {int(subset['Year'].min())}-{int(subset['Year'].max())} "
                  f"({subset['Year'].nunique()} years, {len(subset)} records)")
        
        # Source-wise spatial extent
        print(f"\n📊 Source-wise Spatial Extent:")
        for source in df['HEC_Source'].unique():
            subset = df[df['HEC_Source'] == source]
            print(f"   {source}:")
            print(f"      Lat: {subset['latitudeDD'].min():.4f} to {subset['latitudeDD'].max():.4f}")
            print(f"      Lon: {subset['LongitudeD'].min():.4f} to {subset['LongitudeD'].max():.4f}")
    
    return None


# ============================================================
# SECTION 16: TEMPORAL-SPATIAL COMBINED ANALYSIS
# ============================================================
def temporal_spatial_analysis(df):
    """Combined temporal and spatial analysis."""
    print("\n" + "=" * 60)
    print("  STEP 16: TEMPORAL-SPATIAL COMBINED ANALYSIS")
    print("=" * 60)
    
    # Year-wise spatial centroid movement
    print(f"\n📊 Year-wise Centroid Movement:")
    print(f"   {'Year':<6}{'Count':<8}{'Centroid Lat':<14}{'Centroid Lon':<14}{'Spread(km)'}")
    print(f"   {'-'*56}")
    
    yearly_data = []
    for year in sorted(df['Year'].dropna().unique()):
        year_df = df[df['Year'] == year]
        if len(year_df) > 0:
            c_lat = year_df['latitudeDD'].mean()
            c_lon = year_df['LongitudeD'].mean()
            spread = np.sqrt(year_df['latitudeDD'].var() + year_df['LongitudeD'].var()) * 111.32
            print(f"   {int(year):<6}{len(year_df):<8}{c_lat:<14.5f}{c_lon:<14.5f}{spread:.2f}")
            yearly_data.append({
                'year': year, 'count': len(year_df),
                'centroid_lat': c_lat, 'centroid_lon': c_lon, 'spread': spread
            })
    
    # Spatial shift over time
    if len(yearly_data) > 1:
        first = yearly_data[0]
        last = yearly_data[-1]
        shift_lat = last['centroid_lat'] - first['centroid_lat']
        shift_lon = last['centroid_lon'] - first['centroid_lon']
        shift_km = np.sqrt(shift_lat**2 + shift_lon**2) * 111.32
        print(f"\n📊 Overall Centroid Shift ({int(first['year'])}→{int(last['year'])}):")
        print(f"   Latitude shift: {shift_lat:.5f}° ({shift_lat*111.32:.2f} km)")
        print(f"   Longitude shift: {shift_lon:.5f}° ({shift_lon*111.32:.2f} km)")
        print(f"   Total shift: {shift_km:.2f} km")
    
    # Hotspot persistence
    print(f"\n📊 Hotspot Persistence Analysis:")
    grid_size = 0.009
    df_temp = df.copy()
    df_temp['grid_id'] = ((df_temp['latitudeDD'] / grid_size).astype(int).astype(str) + '_' + 
                          (df_temp['LongitudeD'] / grid_size).astype(int).astype(str))
    
    # Find grids active in multiple years
    grid_year_counts = df_temp.groupby('grid_id')['Year'].nunique().reset_index(name='active_years')
    grid_total = df_temp.groupby('grid_id').size().reset_index(name='total_incidents')
    grid_combined = grid_year_counts.merge(grid_total, on='grid_id')
    
    print(f"   Grids active in 1 year only: {(grid_combined['active_years'] == 1).sum()}")
    print(f"   Grids active in 2-3 years: {((grid_combined['active_years'] >= 2) & (grid_combined['active_years'] <= 3)).sum()}")
    print(f"   Grids active in 4-5 years: {((grid_combined['active_years'] >= 4) & (grid_combined['active_years'] <= 5)).sum()}")
    print(f"   Grids active in >5 years: {(grid_combined['active_years'] > 5).sum()}")
    
    persistent_grids = grid_combined[grid_combined['active_years'] > 5].sort_values('total_incidents', ascending=False)
    if len(persistent_grids) > 0:
        print(f"\n   🔴 Persistent Hotspots (>5 years active):")
        for _, row in persistent_grids.head(10).iterrows():
            print(f"      Grid {row['grid_id']}: {row['active_years']} years, {row['total_incidents']} incidents")
    
    return yearly_data


# ============================================================
# SECTION 17: OUTLIER DETECTION
# ============================================================
def outlier_detection(df):
    """Detect spatial and temporal outliers."""
    print("\n" + "=" * 60)
    print("  STEP 17: OUTLIER DETECTION")
    print("=" * 60)
    
    # IQR method for latitude
    lat = df['latitudeDD']
    Q1_lat = lat.quantile(0.25)
    Q3_lat = lat.quantile(0.75)
    IQR_lat = Q3_lat - Q1_lat
    lat_outliers = df[(lat < Q1_lat - 1.5*IQR_lat) | (lat > Q3_lat + 1.5*IQR_lat)]
    
    # IQR method for longitude
    lon = df['LongitudeD']
    Q1_lon = lon.quantile(0.25)
    Q3_lon = lon.quantile(0.75)
    IQR_lon = Q3_lon - Q1_lon
    lon_outliers = df[(lon < Q1_lon - 1.5*IQR_lon) | (lon > Q3_lon + 1.5*IQR_lon)]
    
    print(f"\n📊 Latitude Outliers (IQR method):")
    print(f"   Q1: {Q1_lat:.6f}, Q3: {Q3_lat:.6f}, IQR: {IQR_lat:.6f}")
    print(f"   Bounds: [{Q1_lat - 1.5*IQR_lat:.6f}, {Q3_lat + 1.5*IQR_lat:.6f}]")
    print(f"   Outliers: {len(lat_outliers)} ({(len(lat_outliers)/len(df))*100:.2f}%)")
    
    print(f"\n📊 Longitude Outliers (IQR method):")
    print(f"   Q1: {Q1_lon:.6f}, Q3: {Q3_lon:.6f}, IQR: {IQR_lon:.6f}")
    print(f"   Bounds: [{Q1_lon - 1.5*IQR_lon:.6f}, {Q3_lon + 1.5*IQR_lon:.6f}]")
    print(f"   Outliers: {len(lon_outliers)} ({(len(lon_outliers)/len(df))*100:.2f}%)")
    
    # Z-score method
    z_lat = np.abs(stats.zscore(lat.dropna()))
    z_lon = np.abs(stats.zscore(lon.dropna()))
    
    print(f"\n📊 Z-score Outliers (|z| > 3):")
    print(f"   Latitude: {(z_lat > 3).sum()} outliers")
    print(f"   Longitude: {(z_lon > 3).sum()} outliers")
    
    return lat_outliers, lon_outliers


# ============================================================
# SECTION 18: SUMMARY STATISTICS TABLE
# ============================================================
def summary_statistics(df):
    """Generate complete summary statistics."""
    print("\n" + "=" * 60)
    print("  STEP 18: COMPLETE SUMMARY STATISTICS")
    print("=" * 60)
    
    print(f"\n📊 Pandas describe():")
    print(df.describe().round(6).to_string())
    
    print(f"\n📊 Additional Statistics:")
    for col in ['latitudeDD', 'LongitudeD', 'Year']:
        if col in df.columns:
            data = df[col].dropna()
            print(f"\n   {col}:")
            print(f"      Coefficient of Variation: {(data.std()/data.mean())*100:.4f}%")
            print(f"      Standard Error: {stats.sem(data):.6f}")
            print(f"      Geometric Mean: {stats.gmean(data[data > 0]):.6f}" if (data > 0).all() else "")
            print(f"      Trimmed Mean (10%): {stats.trim_mean(data, 0.1):.6f}")
    
    return df.describe()


# ============================================================
# SECTION 19: VISUALIZATIONS
# ============================================================
def create_visualizations(df, save_dir='hec_eda_plots'):
    """Create comprehensive visualizations."""
    print("\n" + "=" * 60)
    print("  STEP 19: GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("husl")
    
    # --- Plot 1: Scatter plot of all incidents ---
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    scatter = ax.scatter(df['LongitudeD'], df['latitudeDD'], 
                        c=df['Year'], cmap='viridis', alpha=0.3, s=5)
    plt.colorbar(scatter, ax=ax, label='Year')
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('HEC Incident Locations (Colored by Year)', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/01_spatial_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 01_spatial_scatter.png")
    
    # --- Plot 2: Year-wise distribution ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    year_counts = df['Year'].value_counts().sort_index()
    axes[0].bar(year_counts.index.astype(int), year_counts.values, color='steelblue', alpha=0.8)
    axes[0].set_xlabel('Year', fontsize=12)
    axes[0].set_ylabel('Number of Incidents', fontsize=12)
    axes[0].set_title('Annual Incident Count', fontsize=14)
    axes[0].tick_params(axis='x', rotation=45)
    
    axes[1].plot(year_counts.index.astype(int), year_counts.values, 'ro-', markersize=4)
    axes[1].fill_between(year_counts.index.astype(int), year_counts.values, alpha=0.2, color='red')
    axes[1].set_xlabel('Year', fontsize=12)
    axes[1].set_ylabel('Number of Incidents', fontsize=12)
    axes[1].set_title('Temporal Trend', fontsize=14)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/02_temporal_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 02_temporal_distribution.png")
    
    # --- Plot 3: Latitude and Longitude distributions ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    axes[0, 0].hist(df['latitudeDD'].dropna(), bins=50, color='coral', alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(df['latitudeDD'].mean(), color='red', linestyle='--', label=f"Mean: {df['latitudeDD'].mean():.4f}")
    axes[0, 0].set_title('Latitude Distribution', fontsize=12)
    axes[0, 0].legend()
    
    axes[0, 1].hist(df['LongitudeD'].dropna(), bins=50, color='skyblue', alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(df['LongitudeD'].mean(), color='red', linestyle='--', label=f"Mean: {df['LongitudeD'].mean():.4f}")
    axes[0, 1].set_title('Longitude Distribution', fontsize=12)
    axes[0, 1].legend()
    
    # KDE plots
    sns.kdeplot(data=df, x='latitudeDD', ax=axes[1, 0], fill=True, color='coral')
    axes[1, 0].set_title('Latitude KDE', fontsize=12)
    
    sns.kdeplot(data=df, x='LongitudeD', ax=axes[1, 1], fill=True, color='skyblue')
    axes[1, 1].set_title('Longitude KDE', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/02_coordinate_distributions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 03_coordinate_distributions.png")
    
    # --- Plot 4: Heatmap / 2D Histogram ---
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    hb = ax.hexbin(df['LongitudeD'], df['latitudeDD'], gridsize=50, cmap='YlOrRd', mincnt=1)
    plt.colorbar(hb, ax=ax, label='Count')
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title('HEC Incident Density (Hexbin)', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/04_density_hexbin.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 04_density_hexbin.png")
    
    # --- Plot 5: Box plots ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    axes[0].boxplot(df['latitudeDD'].dropna(), vert=True)
    axes[0].set_title('Latitude Box Plot', fontsize=12)
    
    axes[1].boxplot(df['LongitudeD'].dropna(), vert=True)
    axes[1].set_title('Longitude Box Plot', fontsize=12)
    
    axes[2].boxplot(df['Year'].dropna(), vert=True)
    axes[2].set_title('Year Box Plot', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/05_boxplots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 05_boxplots.png")
    
    # --- Plot 6: Year-wise spatial plots ---
    years = sorted(df['Year'].dropna().unique())
    n_years = len(years)
    n_cols = 4
    n_rows = (n_years + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes.flatten()
    
    for i, year in enumerate(years):
        year_df = df[df['Year'] == year]
        axes[i].scatter(year_df['LongitudeD'], year_df['latitudeDD'], 
                       alpha=0.5, s=10, c='red')
        axes[i].set_title(f'{int(year)} (n={len(year_df)})', fontsize=10)
        axes[i].set_xlim(df['LongitudeD'].min(), df['LongitudeD'].max())
        axes[i].set_ylim(df['latitudeDD'].min(), df['latitudeDD'].max())
    
    # Hide unused axes
    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle('HEC Incidents by Year', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/06_yearly_spatial.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 06_yearly_spatial.png")
    
    # --- Plot 7: Correlation Heatmap ---
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    numeric_cols = ['latitudeDD', 'LongitudeD', 'Year']
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax,
                square=True, linewidths=0.5)
    ax.set_title('Correlation Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/07_correlation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"   ✅ 07_correlation_heatmap.png")
    
    print(f"\n✅ All plots saved to: {save_dir}/")


# ============================================================
# SECTION 20: EXPORT RESULTS
# ============================================================
def export_results(df, grid_counts, save_dir='hec_eda_results'):
    """Export analysis results."""
    print("\n" + "=" * 60)
    print("  STEP 20: EXPORTING RESULTS")
    print("=" * 60)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Clean data
    df.to_csv(f'{save_dir}/cleaned_data.csv', index=False)
    print(f"   ✅ cleaned_data.csv")
    
    # Grid analysis
    if grid_counts is not None:
        grid_counts.to_csv(f'{save_dir}/grid_analysis.csv', index=False)
        print(f"   ✅ grid_analysis.csv")
    
    # Year summary
    year_summary = df.groupby('Year').agg(
        count=('Year', 'size'),
        lat_mean=('latitudeDD', 'mean'),
        lon_mean=('LongitudeD', 'mean'),
        lat_std=('latitudeDD', 'std'),
        lon_std=('LongitudeD', 'std')
    ).reset_index()
    year_summary.to_csv(f'{save_dir}/year_summary.csv', index=False)
    print(f"   ✅ year_summary.csv")
    
    # Statistical summary
    stats_summary = df.describe().round(6)
    stats_summary.to_csv(f'{save_dir}/statistical_summary.csv')
    print(f"   ✅ statistical_summary.csv")
    
    print(f"\n✅ All results saved to: {save_dir}/")


# ============================================================
# SECTION 21: FINAL SUMMARY REPORT
# ============================================================
def final_summary(df, n_clusters, n_noise):
    """Generate final summary report."""
    print("\n" + "=" * 60)
    print("  📋 FINAL EDA SUMMARY REPORT")
    print("=" * 60)
    
    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║           HEC DATA - EDA SUMMARY REPORT                 ║
    ╠══════════════════════════════════════════════════════════╣
    ║ DATASET OVERVIEW                                        ║
    ║   Total Records:      {len(df):>8}                        ║
    ║   Valid Records:      {len(df[df['latitudeDD'] != 0]):>8}                        ║
    ║   Year Range:         {int(df['Year'].min())} - {int(df['Year'].max())}                    ║
    ║   Unique Years:       {df['Year'].nunique():>8}                        ║
    ║   Unique Locations:   {df.groupby(['latitudeDD','LongitudeD']).ngroups:>8}                        ║
    ╠══════════════════════════════════════════════════════════╣
    ║ SPATIAL EXTENT                                          ║
    ║   Latitude:  {df['latitudeDD'].min():.4f} to {df['latitudeDD'].max():.4f}              ║
    ║   Longitude: {df['LongitudeD'].min():.4f} to {df['LongitudeD'].max():.4f}              ║
    ║   Centroid:  ({df['latitudeDD'].mean():.4f}, {df['LongitudeD'].mean():.4f})             ║
    ║   N-S Span:  {(df['latitudeDD'].max()-df['latitudeDD'].min())*111.32:.1f} km                              ║
    ║   E-W Span:  {(df['LongitudeD'].max()-df['LongitudeD'].min())*111.32*np.cos(np.radians(df['latitudeDD'].mean())):.1f} km                              ║
    ╠══════════════════════════════════════════════════════════╣
    ║ CLUSTERING                                              ║
    ║   Clusters Found:     {n_clusters:>8}                        ║
    ║   Noise Points:       {n_noise:>8}                        ║
    ╠══════════════════════════════════════════════════════════╣
    ║ TEMPORAL                                                ║
    ║   Peak Year:          {int(df['Year'].value_counts().idxmax()):>8} ({df['Year'].value_counts().max()} incidents)  ║
    ║   Lowest Year:        {int(df['Year'].value_counts().idxmin()):>8} ({df['Year'].value_counts().min()} incidents)  ║
    ║   Mean/Year:          {len(df)/df['Year'].nunique():>8.1f}                        ║
    ╚══════════════════════════════════════════════════════════╝
    """)


# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    """Main execution pipeline."""
    
    # Configuration
    EXCEL_FILE = 'HEC_2018_2024_combined.xlsx'  # Change to your Excel file
    CSV_FILE = 'HEC_2018_2024_combined.csv'      # Your existing CSV
    
    # Step 1: Try Excel conversion (skip if CSV exists)
    if os.path.exists(CSV_FILE):
        print(f"\n✅ CSV file found: {CSV_FILE}")
        df_raw = None
    elif os.path.exists(EXCEL_FILE):
        df_raw = excel_to_csv(EXCEL_FILE, CSV_FILE)
    else:
        print("❌ No input file found. Please provide the CSV or Excel file path.")
        return
    
    # Step 2: Load data
    df = load_data(CSV_FILE)
    
    # Step 3: Basic inspection
    basic_inspection(df)
    
    # Step 4: Missing values
    missing_value_analysis(df)
    
    # Step 5: Data cleaning
    df_valid, df_clean = data_cleaning(df)
    
    # Step 6: Duplicates
    location_counts = duplicate_analysis(df_valid)
    
    # Step 7: Latitude stats
    latitude_statistics(df_valid)
    
    # Step 8: Longitude stats
    longitude_statistics(df_valid)
    
    # Step 9: Temporal stats
    year_counts = temporal_statistics(df_valid)
    
    # Step 10: Spatial stats
    centroid_lat, centroid_lon = spatial_statistics(df_valid)
    
    # Step 11: Nearby area analysis
    grid_counts = nearby_area_analysis(df_valid, radius_km=1.0)
    
    # Step 12: Clustering
    df_clustered, n_clusters, n_noise = clustering_analysis(df_valid, eps_km=1.0, min_samples=5)
    
    # Step 13: Density
    density, lat_mesh, lon_mesh = density_analysis(df_valid)
    
    # Step 14: Correlation
    corr_matrix = correlation_analysis(df_valid)
    
    # Step 15: Source analysis
    source_analysis(df_valid)
    
    # Step 16: Temporal-spatial
    yearly_data = temporal_spatial_analysis(df_valid)
    
    # Step 17: Outliers
    lat_outliers, lon_outliers = outlier_detection(df_valid)
    
    # Step 18: Summary
    summary_statistics(df_valid)
    
    # Step 19: Visualizations
    create_visualizations(df_valid)
    
    # Step 20: Export
    export_results(df_valid, grid_counts)
    
    # Step 21: Final summary
    final_summary(df_valid, n_clusters, n_noise)
    
    print("\n" + "=" * 60)
    print("  ✅ EDA PIPELINE COMPLETE!")
    print("=" * 60)


# ============================================================
# RUN
# ============================================================
if __name__ == "__main__":
    main()