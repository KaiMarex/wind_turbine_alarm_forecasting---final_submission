"""
Data Loader for Wind Turbine Alarm Forecasting PoC.

This module:
1. Loads SCADA data from Hill of Towie wind farm
2. Loads alarm logs
3. Selects 10 most relevant features
4. Creates binary alarm labels
5. Samples 10,000 rows for PoC
6. Saves processed data for training

Usage:
    python src/poc/data_loader.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import our config
import config

# FUNCTION 1: Load SCADA Data
# ---------------------------------
def load_scada_data(month="08", year="2024"):
    """
    Load SCADA data from Hill of Towie dataset.
    
    Args:
        month: Month string (e.g., "08" for August)
        year: Year string (e.g., "2024")
        
    Returns:
        DataFrame with SCADA data
    """
    print(f"\nLoading SCADA data for {year}-{month}...")
    
    # Build file path
    data_path = (config.data_dir / "raw" / "hill_of_towie_windturbine_data" / 
                 year / f"tblSCTurbine_{year}_{month}.csv")
    
    # Check if file exists
    if not data_path.exists():
        raise FileNotFoundError(f"SCADA file not found: {data_path}")
    
    # Load CSV
    df = pd.read_csv(data_path)
    
    # Rename columns for easier access
    df = df.rename(columns={
        'TimeStamp': 'timestamp',
        'StationId': 'turbine_id'
    })
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"   Loaded {len(df):,} rows")
    print(f"   Found {df['turbine_id'].nunique()} turbines")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"   Available features: {len(df.columns) - 2}")  # -2 for timestamp & turbine_id

    return df


# FUNCTION 2: Load Alarm Data
# ---------------------------------
def load_alarm_data(month="08", year="2024"):
    """
    Load alarm logs from Hill of Towie dataset.
    
    Args:
        month: Month string (e.g., "08" for August)
        year: Year string (e.g., "2024")
        
    Returns:
        DataFrame with alarm events
    """
    print(f"\nLoading alarm data for {year}-{month}...")
    
    # Build file path
    data_path = (config.data_dir / "raw" / "hill_of_towie_windturbine_data" / 
                 year / f"tblAlarmLog_{year}_{month}.csv")
    
    # Check if file exists
    if not data_path.exists():
        raise FileNotFoundError(f"Alarm file not found: {data_path}")
    
    # Load CSV
    df = pd.read_csv(data_path)
    
    # Rename columns
    df = df.rename(columns={
        'TimeOn': 'alarm_time',
        'TimeOff': 'alarm_off',
        'StationNr': 'turbine_id',
        'Alarmcode': 'alarm_code'
    })
    
    # Convert timestamps
    df['alarm_time'] = pd.to_datetime(df['alarm_time'])
    
    # Sort by time
    df = df.sort_values('alarm_time').reset_index(drop=True)
    
    print(f"   Loaded {len(df):,} alarm events")
    print(f"   Date range: {df['alarm_time'].min()} to {df['alarm_time'].max()}")
    print(f"   Unique alarm codes: {df['alarm_code'].nunique()}")
    print(f"   Alarms per turbine: {len(df) / df['turbine_id'].nunique():.0f} avg")

    return df


# FUNCTION 3: Merge SCADA with Alarms
# ---------------------------------
def merge_scada_with_alarms(scada_df, alarm_df):
    """
    Merge SCADA data with alarm labels.
    Creates binary label: 1 if alarm occurred in next 10 minutes, 0 otherwise.
    
    Args:
        scada_df: SCADA DataFrame
        alarm_df: Alarm DataFrame
        
    Returns:
        DataFrame with 'alarm_label' column (0 or 1)
    """
    print("\n[MERGE] Merging SCADA with alarms...")
    
    # Create a copy to avoid modifying original
    df = scada_df.copy()
    
    # Initialize alarm_label column to 0 (no alarm)
    df['alarm_label'] = 0
    
    # For each alarm event, mark the preceding SCADA records
    alarm_count = 0
    
    for idx, alarm_row in alarm_df.iterrows():
        alarm_time = alarm_row['alarm_time']
        turbine_id = alarm_row['turbine_id']
        
        # Find SCADA rows for this turbine within 10 minutes BEFORE the alarm
        # This creates our forecasting task: predict alarm 10 min ahead
        time_window_start = alarm_time - pd.Timedelta(minutes=10)
        time_window_end = alarm_time
        
        # Mark matching SCADA rows as "alarm imminent"
        mask = (
            (df['turbine_id'] == turbine_id) &
            (df['timestamp'] >= time_window_start) &
            (df['timestamp'] < time_window_end)
        )
        
        df.loc[mask, 'alarm_label'] = 1
        alarm_count += mask.sum()
    
    # Calculate class distribution
    alarm_rows = (df['alarm_label'] == 1).sum()
    normal_rows = (df['alarm_label'] == 0).sum()
    alarm_percentage = (alarm_rows / len(df)) * 100
    
    print(f"   Labeled {alarm_rows:,} rows as 'alarm imminent' ({alarm_percentage:.1f}%)")
    print(f"   Labeled {normal_rows:,} rows as 'normal operation' ({100-alarm_percentage:.1f}%)")
    print(f"   Class ratio (normal:alarm) = {normal_rows/alarm_rows:.1f}:1")
    
    return df

# FUNCTION 4: Select Top Features
# ---------------------------------
def select_top_features(df, n_features=10):
    """
    Selecting the most relevant features for alarm prediction.
    
    Args:
        df: DataFrame with SCADA data and alarm_label
        n_features: Number of features to select (default: 10)
        
    Returns:
        List of selected feature names
    """
    
    # Get all numeric columns except timestamp, turbine_id, and alarm_label
    feature_cols = [col for col in df.columns if col not in 
                    ['timestamp', 'turbine_id', 'alarm_label', 'wtc_CurTime_endvalue']]
    
    # Calculate correlation with alarm_label
    correlations = {}
    for col in feature_cols:
        # Handle any NaN values
        valid_data = df[[col, 'alarm_label']].dropna()
        if len(valid_data) > 0:
            corr = valid_data[col].corr(valid_data['alarm_label'])
            correlations[col] = abs(corr)  # Use absolute value
    
    # Sort by correlation (highest first)
    sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
    
    # Select top N features
    selected_features = [feat[0] for feat in sorted_features[:n_features]]
    
    # Print selected features
    print(f"   Selected features (by correlation with alarms):")
    for i, (feat, corr) in enumerate(sorted_features[:n_features], 1):
        # Shorten long feature names for display
        feat_short = feat.replace('wtc_', '')
        print(f"   {i:2d}. {feat_short:40s} (corr: {corr:.4f})")
    
    return selected_features


# FUNCTION 5: Sample Data for PoC
# ---------------------------------
def sample_data_for_poc(df, selected_features, sample_size=10000):
    """
    Sample data for PoC while maintaining class balance.
    Using stratified sampling to keep alarm ratio similar.
    
    Args:
        df: Full DataFrame
        selected_features: List of feature column names
        sample_size: Number of rows to sample
        
    Returns:
        Sampled DataFrame with only selected features + labels
    """
    print(f"\n[SAMPLING] Creating PoC dataset ({sample_size:,} rows)...")
    
    # Separate alarm and normal samples
    alarm_samples = df[df['alarm_label'] == 1]
    normal_samples = df[df['alarm_label'] == 0]
    
    # Calculate how many of each class to sample
    # Maintain roughly the same ratio as original data
    alarm_ratio = len(alarm_samples) / len(df)
    n_alarm = int(sample_size * alarm_ratio)
    n_normal = sample_size - n_alarm
    
    print(f"   Original alarm ratio: {alarm_ratio*100:.1f}%")
    print(f"   Sampling {n_alarm:,} alarm rows + {n_normal:,} normal rows")
    
    # Random sample from each class
    sampled_alarm = alarm_samples.sample(n=min(n_alarm, len(alarm_samples)), 
                                         random_state=config.random_seed)
    sampled_normal = normal_samples.sample(n=min(n_normal, len(normal_samples)), 
                                           random_state=config.random_seed)
    
    # Combine samples
    sampled_df = pd.concat([sampled_alarm, sampled_normal], ignore_index=True)
    
    # Shuffle the combined data
    sampled_df = sampled_df.sample(frac=1, random_state=config.random_seed).reset_index(drop=True)
    
    # Keep only: timestamp, turbine_id, selected features, and alarm_label
    columns_to_keep = ['timestamp', 'turbine_id'] + selected_features + ['alarm_label']
    sampled_df = sampled_df[columns_to_keep]
    
    print(f"   Final sample size: {len(sampled_df):,} rows")
    print(f"   Final columns: {len(sampled_df.columns)} (2 ID cols + 10 features + 1 label)")
    print(f"   Alarm distribution:")
    print(f"      Normal (0): {(sampled_df['alarm_label']==0).sum():,} ({(sampled_df['alarm_label']==0).sum()/len(sampled_df)*100:.1f}%)")
    print(f"      Alarm  (1): {(sampled_df['alarm_label']==1).sum():,} ({(sampled_df['alarm_label']==1).sum()/len(sampled_df)*100:.1f}%)")
    
    return sampled_df


# FUNCTION 6: Save Processed Data
# ---------------------------------
def save_processed_data(df, filename="poc_data.csv"):
    """
    Save processed data to the processed folder.
    
    Args:
        df: DataFrame to save
        filename: Output filename (default: poc_data.csv)
    """
    print(f"\n[SAVE] Saving processed data...")
    
    # Create processed directory if it doesn't exist
    processed_dir = config.data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Full output path
    output_path = processed_dir / filename
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    # Calculate file size
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    
    print(f"   Saved to: {output_path}")
    print(f"   File size: {file_size_mb:.2f} MB")
    print(f"   Rows: {len(df):,}")
    print(f"   Columns: {len(df.columns)}")
    
    return output_path


# FUNCTION 7: Main Pipeline
# ---------------------------------
def prepare_poc_data(month="08", year="2024", sample_size=10000, n_features=10):
    """
    Complete pipeline to prepare PoC data.
    Loads, merges, selects features, samples, and saves data.
    
    Args:
        month: Month to process (default: "08")
        year: Year to process (default: "2024")
        sample_size: Number of rows to sample (default: 10000)
        n_features: Number of features to select (default: 10)
        
    Returns:
        Path to saved CSV file
    """
    print("="*70)
    print("WIND TURBINE ALARM FORECASTING - PoC DATA PREPARATION")
    print("="*70)
    
    # Step 1: Load SCADA data
    scada_df = load_scada_data(month=month, year=year)
    
    # Step 2: Load alarm data
    alarm_df = load_alarm_data(month=month, year=year)
    
    # Step 3: Merge SCADA with alarms
    merged_df = merge_scada_with_alarms(scada_df, alarm_df)
    
    # Step 4: Select top features
    selected_features = select_top_features(merged_df, n_features=n_features)
    
    # Step 5: Sample data
    sampled_df = sample_data_for_poc(merged_df, selected_features, 
                                     sample_size=sample_size)
    
    # Step 6: Save processed data
    output_path = save_processed_data(sampled_df, filename="poc_data.csv")
    
    print("\n" + "="*70)
    print("DATA PREPARATION COMPLETE")
    print("="*70)
    print(f"Output file: {output_path}")
    print(f"Ready for model training!")
    print("="*70 + "\n")
    
    return output_path

# MAIN EXECUTION (when running this file directly)
# ---------------------------------
if __name__ == "__main__":
    # Run the complete pipeline
    output_path = prepare_poc_data()
    
    # Quick verification
    print("\nVerifying saved data...")
    df_check = pd.read_csv(output_path)
    print(f"Loaded back: {df_check.shape}")
    print(f"Columns: {list(df_check.columns)}")
    print(f"\nFirst few rows:")
    print(df_check.head())
