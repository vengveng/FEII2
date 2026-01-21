"""
Bacon-Goodman Decomposition - Exact Implementation
Using the formulas from Goodman-Bacon (2021) equations (7)-(9) and (10a)-(10g)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "processed"
TABLES_DIR = BASE_DIR / "tables"


def compute_group_means(df, cohort, years, y_col='ln_policies'):
    """Compute mean outcome for a cohort over specified years."""
    mask = (df['cohort'] == cohort) & (df['year'].isin(years))
    subset = df[mask]
    if len(subset) == 0:
        return np.nan
    return subset[y_col].mean()


def bacon_decomposition_exact(df):
    """
    Compute the exact Bacon-Goodman decomposition.
    """
    # Get cohorts and years
    all_years = sorted(df['year'].unique())
    T = len(all_years)
    min_year, max_year = min(all_years), max(all_years)
    
    cohorts = sorted(df['cohort'].unique())
    never_treated = 0 if 0 in cohorts else None
    treated_cohorts = sorted([c for c in cohorts if c > 0])
    
    print(f"Sample: {min_year}-{max_year} ({T} years)")
    print(f"Cohorts: {len(treated_cohorts)} treated" + 
          (f", 1 never-treated" if never_treated is not None else ""))
    
    # --- Compute cohort shares n_g (using unit counts) ---
    total_units = df['id_num'].nunique()
    unit_counts = df.groupby('cohort')['id_num'].nunique()
    n_g = {g: unit_counts.get(g, 0) / total_units for g in cohorts}
    
    print(f"\nTotal units: {total_units}")
    print(f"Never-treated share: {n_g.get(0, 0):.4f}")
    print(f"Treated shares range: {min(n_g[g] for g in treated_cohorts):.4f} - "
          f"{max(n_g[g] for g in treated_cohorts):.4f}")
    
    # --- Compute treated time shares D_g ---
    # D_g = fraction of periods cohort g is treated
    D_g = {}
    for g in cohorts:
        if g == 0:  # Never-treated
            D_g[g] = 0.0
        else:
            # Number of treated periods / total periods
            treated_periods = len([t for t in all_years if t >= g])
            D_g[g] = treated_periods / T
    
    print(f"\nTreated time shares D_g range: {min(D_g[g] for g in treated_cohorts):.4f} - "
          f"{max(D_g[g] for g in treated_cohorts):.4f}")
    
    # --- Compute total variance V^D (two-way demeaned D) ---
    def two_way_demean_d(df):
        d = df['D'].to_numpy().astype(float)
        d_bar = d.mean()
        d_i = df.groupby('id_num')['D'].transform('mean').to_numpy()
        d_t = df.groupby('year')['D'].transform('mean').to_numpy()
        return d - d_i - d_t + d_bar
    
    d_tilde = two_way_demean_d(df)
    # N_obs = len(df)
    # V_D_total = np.sum(d_tilde ** 2) / N_obs  # Per-observation variance
    N = df['id_num'].nunique()
    T = df['year'].nunique()
    V_D_total = np.sum(d_tilde ** 2) / (N * T)
    
    print(f"\nTotal V^D (per obs): {V_D_total:.6f}")
    
    # --- Define time windows ---
    def PRE(k):
        return [t for t in all_years if t < k]
    
    def POST(k):
        return [t for t in all_years if t >= k]
    
    def MID(k, ell):
        return [t for t in all_years if k <= t < ell]
    
    # --- Compute components ---
    components = []
    
    # (A) Treated vs Never-Treated (equation 10b)
    if never_treated is not None:
        print("\nComputing Treated vs Never-Treated...")
        for k in treated_cohorts:
            pre_k = PRE(k)
            post_k = POST(k)
            
            if len(pre_k) == 0 or len(post_k) == 0:
                continue
            
            # 2x2 DiD estimator (10b)
            y_k_post = compute_group_means(df, k, post_k)
            y_k_pre = compute_group_means(df, k, pre_k)
            y_U_post = compute_group_means(df, never_treated, post_k)
            y_U_pre = compute_group_means(df, never_treated, pre_k)
            
            if any(np.isnan([y_k_post, y_k_pre, y_U_post, y_U_pre])):
                continue
            
            beta_kU = (y_k_post - y_k_pre) - (y_U_post - y_U_pre)
            
            # Relative size within pair
            n_kU = n_g[k] / (n_g[k] + n_g[never_treated])
            
            # Variance V^D_kU (equation 7)
            V_D_kU = n_kU * (1 - n_kU) * D_g[k] * (1 - D_g[k])
            
            # Weight s_kU (equation 10e)
            s_kU = ((n_g[k] + n_g[never_treated]) ** 2 * V_D_kU) / V_D_total
            
            components.append({
                'type': 'Treated vs Never Treated',
                'cohort_1': k,
                'cohort_2': 0,
                'estimate': beta_kU,
                'weight': s_kU
            })
    
    # (B) & (C) Treated vs Treated comparisons
    print("Computing Treated vs Treated...")
    for k, ell in combinations(treated_cohorts, 2):
        # k < ell by construction
        pre_k = PRE(k)
        mid_k_ell = MID(k, ell)
        post_ell = POST(ell)
        
        # Need MID and POST for (C); need PRE additionally for (B)
        if len(mid_k_ell) == 0 or len(post_ell) == 0:
            continue
        
        # Relative size within pair
        n_kl = n_g[k] / (n_g[k] + n_g[ell])
        
        # --- (B) Earlier vs Later: k treated, ell as control (10c) ---
        # Only possible if pre_k exists
        if len(pre_k) > 0:
            y_k_mid = compute_group_means(df, k, mid_k_ell)
            y_k_pre = compute_group_means(df, k, pre_k)
            y_ell_mid = compute_group_means(df, ell, mid_k_ell)
            y_ell_pre = compute_group_means(df, ell, pre_k)
            
            if not any(np.isnan([y_k_mid, y_k_pre, y_ell_mid, y_ell_pre])):
                beta_k_kl = (y_k_mid - y_k_pre) - (y_ell_mid - y_ell_pre)
                
                # Variance V^{D,k}_{kl} (equation 8)
                if (1 - D_g[ell]) > 0:
                    V_D_k_kl = (n_kl * (1 - n_kl) * 
                               ((D_g[k] - D_g[ell]) / (1 - D_g[ell])) * 
                               ((1 - D_g[k]) / (1 - D_g[ell])))
                    
                    # Weight s^k_{kl} (equation 10f)
                    s_k_kl = (((n_g[k] + n_g[ell]) * (1 - D_g[ell])) ** 2 * V_D_k_kl) / V_D_total
                    
                    components.append({
                        'type': 'Earlier vs Later Treated',
                        'cohort_1': k,
                        'cohort_2': ell,
                        'estimate': beta_k_kl,
                        'weight': s_k_kl
                    })
        
        # --- (C) Later vs Earlier: ell treated, k as control (10d) ---
        # Does NOT require pre_k - uses MID and POST only
        y_ell_post = compute_group_means(df, ell, post_ell)
        y_k_post = compute_group_means(df, k, post_ell)
        y_k_mid = compute_group_means(df, k, mid_k_ell)
        y_ell_mid_for_c = compute_group_means(df, ell, mid_k_ell)
        
        if not any(np.isnan([y_ell_post, y_ell_mid_for_c, y_k_post, y_k_mid])):
            beta_ell_kl = (y_ell_post - y_ell_mid_for_c) - (y_k_post - y_k_mid)
            
            # Variance V^{D,ell}_{kl} (equation 9)
            if D_g[k] > 0:
                V_D_ell_kl = (n_kl * (1 - n_kl) * 
                             (D_g[ell] / D_g[k]) * 
                             ((D_g[k] - D_g[ell]) / D_g[k]))
                
                # Weight s^ell_{kl} (equation 10g)
                s_ell_kl = (((n_g[k] + n_g[ell]) * D_g[k]) ** 2 * V_D_ell_kl) / V_D_total
                
                # Label: "Later vs Always Treated" if k has no pre-periods (always treated in sample)
                # Otherwise: "Later vs Earlier Treated"
                label = 'Later vs Always Treated' if len(pre_k) == 0 else 'Later vs Earlier Treated'
                
                components.append({
                    'type': label,
                    'cohort_1': ell,  # Later cohort
                    'cohort_2': k,    # Earlier cohort (control)
                    'estimate': beta_ell_kl,
                    'weight': s_ell_kl
                })
    
    # Convert to DataFrame
    bacon_df = pd.DataFrame(components)
    
    print(f"\nTotal components: {len(bacon_df)}")
    
    # --- Verify decomposition identity ---
    sum_weights = bacon_df['weight'].sum()
    twfe_from_decomp = (bacon_df['weight'] * bacon_df['estimate']).sum()
    
    # Compute actual TWFE for comparison
    y_tilde = df['ln_policies'].to_numpy() - \
              df.groupby('id_num')['ln_policies'].transform('mean').to_numpy() - \
              df.groupby('year')['ln_policies'].transform('mean').to_numpy() + \
              df['ln_policies'].mean()
    
    twfe_actual = np.sum(d_tilde * y_tilde) / np.sum(d_tilde ** 2)
    
    print("\n" + "=" * 60)
    print("VERIFICATION OF DECOMPOSITION IDENTITY")
    print("=" * 60)
    print(f"Sum of weights: {sum_weights:.6f} (should be ≈ 1)")
    print(f"TWFE from decomposition: {twfe_from_decomp:.6f}")
    print(f"TWFE actual (unit-level): {twfe_actual:.6f}")
    print(f"Difference: {abs(twfe_from_decomp - twfe_actual):.6f}")
    
    return bacon_df, twfe_actual


def main():
    print("=" * 70)
    print("BACON-GOODMAN DECOMPOSITION - EXACT IMPLEMENTATION")
    print("Using formulas from Goodman-Bacon (2021)")
    print("=" * 70)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv(DATA_DIR / "analysis_data.csv")
    df = df[['id_num', 'year', 'ln_policies', 'cohort', 'D']].dropna(subset=['ln_policies'])
    print(f"Loaded {len(df):,} observations")
    
    # Run exact decomposition
    bacon_df, twfe_actual = bacon_decomposition_exact(df)
    
    # Summary by type
    print("\n" + "=" * 70)
    print("SUMMARY BY COMPARISON TYPE")
    print("=" * 70)
    
    summary = bacon_df.groupby('type').agg(
        n_comparisons=('estimate', 'count'),
        total_weight=('weight', 'sum'),
        weighted_estimate=('estimate', lambda x: np.average(x, weights=bacon_df.loc[x.index, 'weight']) 
                          if bacon_df.loc[x.index, 'weight'].sum() > 0 else np.nan),
        contribution=('weight', lambda x: (x * bacon_df.loc[x.index, 'estimate']).sum())
    ).reset_index()
    
    print(summary.to_string(index=False))
    
    # Late-to-early analysis
    late_early = bacon_df[bacon_df['type'] == 'Later vs Earlier Treated']
    if len(late_early) > 0:
        print("\n" + "-" * 50)
        print("LATE-TO-EARLY COMPARISONS (Problematic)")
        print("-" * 50)
        
        weight_le = late_early['weight'].sum()
        att_le = np.average(late_early['estimate'], weights=late_early['weight'])
        contrib_le = (late_early['weight'] * late_early['estimate']).sum()
        
        print(f"Number of 2×2 comparisons: {len(late_early)}")
        print(f"Total weight: {weight_le:.4f} ({100*weight_le:.1f}%)")
        print(f"ATT implied: {att_le:.4f}")
        print(f"Contribution to TWFE: {contrib_le:.4f}")
    
    # Save outputs
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    bacon_df.to_csv(TABLES_DIR / "tab_bacon_decomp.csv", index=False)
    summary.to_csv(TABLES_DIR / "tab_bacon_summary.csv", index=False)
    print(f"\nSaved: tables/tab_bacon_decomp.csv, tables/tab_bacon_summary.csv")
    
    print("\n" + "=" * 70)
    print("DECOMPOSITION COMPLETE")
    print("=" * 70)
    
    return bacon_df


if __name__ == "__main__":
    bacon_df = main()
