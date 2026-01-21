"""
Flood Insurance Event Study - Data Processing
Replication of Gallagher (2014) with modern DiD methods

This script processes the raw data and prepares it for event study analysis.
All key empirical choices are organized in the CONTROL PANEL below.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations

# =============================================================================
# CONTROL PANEL - All empirical choices centralized here
# =============================================================================

T_PRE = 10          # Individual dummies for relative time -T_PRE to -1
T_POST = 10         # Individual dummies for relative time 0 to T_POST
T_BIN_PRE = 11      # Bin for relative time <= -T_BIN_PRE
T_BIN_POST = 11     # Bin for relative time >= T_BIN_POST
OMIT_REL = -1       # Reference period (omitted dummy)

FE_SPEC = "state_year"  # Options: "state_year" or "year"
CLUSTER_VAR = "state"   # Options: "state" or "id_num"

INCLUDE_NEVER_TREATED = True
SAMPLE_YEARS = (1990, 2007)

# =============================================================================
# Paths
# =============================================================================

BASE_DIR = Path(__file__).parent
DATA_RAW = BASE_DIR / "data" / "raw" / "PS2_data.dta"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"

# =============================================================================
# Main Processing
# =============================================================================

def main():
    print("=" * 70)
    print("FLOOD INSURANCE EVENT STUDY - DATA PROCESSING")
    print("=" * 70)
    
    # --- Load data ---
    print("\nLoading data...")
    df = pd.read_stata(DATA_RAW)
    print(f"Loaded {len(df):,} observations, {df['id_num'].nunique():,} communities")
    
    # --- Construct treatment timing (g = flood year) ---
    print("\nConstructing treatment timing...")
    flood_years = df[df['hityear'] == 1].groupby('id_num')['year'].first().reset_index()
    flood_years.columns = ['id_num', 'g']
    df = df.merge(flood_years, on='id_num', how='left')
    
    n_treated = df['g'].notna().groupby(df['id_num']).first().sum()
    print(f"Treated communities: {n_treated:,}")
    print(f"Never-treated communities: {df['id_num'].nunique() - n_treated:,}")
    
    # --- Create relative time ---
    df['rel'] = df['year'] - df['g']
    
    # --- Apply binning ---
    df['rel_binned'] = df['rel'].copy()
    df.loc[df['rel'] <= -T_BIN_PRE, 'rel_binned'] = -T_BIN_PRE
    df.loc[df['rel'] >= T_BIN_POST, 'rel_binned'] = T_BIN_POST
    
    # --- Create event-time dummies ---
    print("\nCreating event-time dummies...")
    rel_values = list(range(-T_PRE, T_POST + 1))
    if T_BIN_PRE > T_PRE:
        rel_values = [-T_BIN_PRE] + rel_values
    if T_BIN_POST > T_POST:
        rel_values = rel_values + [T_BIN_POST]
    rel_values = [r for r in rel_values if r != OMIT_REL]
    
    for r in rel_values:
        col_name = f'W_neg{abs(r)}' if r < 0 else f'W_{r}'
        df[col_name] = (df['rel_binned'] == r).astype(int)
        df.loc[df['rel_binned'].isna(), col_name] = 0
    
    print(f"Created {len(rel_values)} event-time dummies")
    
    # --- Create treatment indicator D ---
    df['D'] = ((df['year'] >= df['g']) & df['g'].notna()).astype(int)
    print(f"Treated observations (D=1): {df['D'].sum():,}")
    
    # --- Create state×year interaction ---
    df['state_year'] = df['state'].astype(str) + '_' + df['year'].astype(str)
    
    # --- Create cohort variable (0 for never-treated) ---
    df['cohort'] = df['g'].fillna(0).astype(int)
    
    # --- Apply sample filters ---
    print("\nApplying sample filters...")
    df = df[(df['year'] >= SAMPLE_YEARS[0]) & (df['year'] <= SAMPLE_YEARS[1])]
    if not INCLUDE_NEVER_TREATED:
        df = df[df['g'].notna()]
    print(f"Final sample: {len(df):,} observations")
    
    # --- Create collapsed cohort×year panel for Bacon decomposition ---
    print("\nCreating collapsed cohort×year panel for Bacon decomposition...")
    
    cohort_year = (
        df.groupby(['cohort', 'year'])
        .agg(
            y_bar=('ln_policies', 'mean'),
            n=('id_num', 'nunique')
        )
        .reset_index()
    )
    
    # Add treatment indicator D at cohort-year level
    cohort_year['D'] = (cohort_year['year'] >= cohort_year['cohort']).astype(int)
    cohort_year.loc[cohort_year['cohort'] == 0, 'D'] = 0  # Never-treated always D=0
    
    cohort_n = (
        df.groupby('cohort')['id_num']
        .nunique()
        .reset_index(name='n_cohort')
    )
    
    print(f"Cohort-year panel: {len(cohort_year)} cells")
    print(f"Number of cohorts: {len(cohort_n)}")
    
    # --- Save outputs ---
    print("\nSaving outputs...")
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(DATA_PROCESSED_DIR / "analysis_data.csv", index=False)
    cohort_year.to_csv(DATA_PROCESSED_DIR / "cohort_year.csv", index=False)
    cohort_n.to_csv(DATA_PROCESSED_DIR / "cohort_n.csv", index=False)
    
    # Configuration
    config = pd.DataFrame([{
        'T_PRE': T_PRE, 'T_POST': T_POST,
        'T_BIN_PRE': T_BIN_PRE, 'T_BIN_POST': T_BIN_POST,
        'OMIT_REL': OMIT_REL, 'FE_SPEC': FE_SPEC,
        'CLUSTER_VAR': CLUSTER_VAR,
        'INCLUDE_NEVER_TREATED': INCLUDE_NEVER_TREATED,
        'SAMPLE_YEARS_START': SAMPLE_YEARS[0],
        'SAMPLE_YEARS_END': SAMPLE_YEARS[1]
    }])
    config.to_csv(DATA_PROCESSED_DIR / "config.csv", index=False)
    
    # Summary statistics
    (BASE_DIR / "tables").mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame({
        'Statistic': ['Total observations', 'Unique communities', 'Unique states',
                      'Year range', 'Treated communities', 'Never-treated communities',
                      'Treated observations (D=1)', 'Mean ln_policies', 'SD ln_policies'],
        'Value': [f"{len(df):,}", f"{df['id_num'].nunique():,}", f"{df['state'].nunique():,}",
                  f"{int(df['year'].min())}-{int(df['year'].max())}",
                  f"{df[df['g'].notna()]['id_num'].nunique():,}",
                  f"{df[df['g'].isna()]['id_num'].nunique():,}",
                  f"{df['D'].sum():,}", f"{df['ln_policies'].mean():.4f}",
                  f"{df['ln_policies'].std():.4f}"]
    })
    summary.to_csv(BASE_DIR / "tables" / "tab_summary_stats.csv", index=False)
    
    print(f"Saved: analysis_data.csv, cohort_year.csv, cohort_n.csv, config.csv")
    
    print("\n" + "=" * 70)
    print("DATA PROCESSING COMPLETE")
    print("=" * 70)
    
    return df


if __name__ == "__main__":
    df = main()
