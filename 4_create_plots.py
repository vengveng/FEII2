"""
Flood Insurance Event Study - Plot Generation
Reads results from R analysis and creates publication-quality figures.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = BASE_DIR / "tables"
GRAPHS_DIR = BASE_DIR / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# Style settings
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'figure.figsize': (10, 6),
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False
})


def plot_event_study_twfe():
    """Plot TWFE event study coefficients - coefficient plot style."""
    print("Creating TWFE event study plot...")
    
    df = pd.read_csv(RESULTS_DIR / "coef_twfe.csv")
    
    fig, ax = plt.subplots()
    
    # Reference lines (thick, behind data)
    ax.axhline(y=0, color='black', linewidth=1.5, zorder=1)
    ax.axvline(x=-0.5, color='darkred', linewidth=1.5, linestyle='-', zorder=1)
    
    # Error bars (whiskers) + points
    ax.errorbar(df['rel'], df['estimate'], 
                yerr=[df['estimate'] - df['ci_lower'], df['ci_upper'] - df['estimate']],
                fmt='o', color='steelblue', markersize=7, capsize=3, 
                capthick=1.5, elinewidth=1.5, zorder=2)
    
    ax.set_xlabel('Event Time (years relative to flood)')
    ax.set_ylabel(r'Coefficient $\hat{\beta}_r$ (log points)')
    ax.set_title('TWFE Event Study: Flood Insurance Take-up', fontweight='bold')
    
    # X-axis ticks at each event time
    ax.set_xticks(df['rel'])
    ax.set_xticklabels([int(x) for x in df['rel']], fontsize=9)
    
    ax.set_xlim(df['rel'].min() - 0.5, df['rel'].max() + 0.5)
    
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "fig_eventstudy_twfe.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {GRAPHS_DIR / 'fig_eventstudy_twfe.png'}")


def plot_event_study_imputation_manual():
    """Plot imputation estimator event study coefficients (manual method)."""
    print("Creating imputation event study plot (manual method)...")
    
    df = pd.read_csv(RESULTS_DIR / "coef_imputation.csv")
    
    fig, ax = plt.subplots()
    
    # Reference lines
    ax.axhline(y=0, color='black', linewidth=1.5, zorder=1)
    ax.axvline(x=-0.5, color='darkred', linewidth=1.5, linestyle='-', zorder=1)
    
    # Error bars + points
    ax.errorbar(df['rel'], df['estimate'], 
                yerr=[df['estimate'] - df['ci_lower'], df['ci_upper'] - df['estimate']],
                fmt='o', color='darkgreen', markersize=7, capsize=3,
                capthick=1.5, elinewidth=1.5, zorder=2)
    
    ax.set_xlabel('Event Time (years relative to flood)')
    ax.set_ylabel(r'Imputed Treatment Effect $\hat{\tau}$')
    ax.set_title('Imputation Estimator (Manual): Flood Insurance Take-up', fontweight='bold')
    
    ax.set_xticks(df['rel'])
    ax.set_xticklabels([int(x) for x in df['rel']], fontsize=9)
    ax.set_xlim(df['rel'].min() - 0.5, df['rel'].max() + 0.5)
    
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "fig_eventstudy_imputation_manual.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {GRAPHS_DIR / 'fig_eventstudy_imputation_manual.png'}")


def plot_event_study_imputation_pkg():
    """Plot imputation estimator event study coefficients (R package method)."""
    print("Creating imputation event study plot (R package method)...")
    
    df = pd.read_csv(RESULTS_DIR / "coef_imputation_pkg.csv")
    
    fig, ax = plt.subplots()
    
    # Reference lines
    ax.axhline(y=0, color='black', linewidth=1.5, zorder=1)
    ax.axvline(x=-0.5, color='darkred', linewidth=1.5, linestyle='-', zorder=1)
    
    # Error bars + points
    ax.errorbar(df['rel'], df['estimate'], 
                yerr=[df['estimate'] - df['ci_lower'], df['ci_upper'] - df['estimate']],
                fmt='s', color='purple', markersize=7, capsize=3,
                capthick=1.5, elinewidth=1.5, zorder=2)
    
    ax.set_xlabel('Event Time (years relative to flood)')
    ax.set_ylabel(r'Imputed Treatment Effect $\hat{\tau}$')
    ax.set_title('Imputation Estimator (didimputation): Flood Insurance Take-up', fontweight='bold')
    
    ax.set_xticks(df['rel'])
    ax.set_xticklabels([int(x) for x in df['rel']], fontsize=9)
    ax.set_xlim(df['rel'].min() - 0.5, df['rel'].max() + 0.5)
    
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "fig_eventstudy_imputation_pkg.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {GRAPHS_DIR / 'fig_eventstudy_imputation_pkg.png'}")


def plot_event_study_imputation_comparison():
    """Plot comparison of manual vs R package imputation estimators."""
    print("Creating imputation methods comparison plot...")
    
    manual = pd.read_csv(RESULTS_DIR / "coef_imputation.csv")
    pkg = pd.read_csv(RESULTS_DIR / "coef_imputation_pkg.csv")
    
    fig, ax = plt.subplots()
    
    # Reference lines
    ax.axhline(y=0, color='black', linewidth=1.5, zorder=1)
    ax.axvline(x=-0.5, color='darkred', linewidth=1.5, linestyle='-', zorder=1)
    
    # Manual (slightly offset left)
    ax.errorbar(manual['rel'] - 0.1, manual['estimate'], 
                yerr=[manual['estimate'] - manual['ci_lower'], manual['ci_upper'] - manual['estimate']],
                fmt='o', color='darkgreen', markersize=6, capsize=2.5,
                capthick=1.2, elinewidth=1.2, label='Manual', zorder=2)
    
    # R Package (slightly offset right)
    ax.errorbar(pkg['rel'] + 0.1, pkg['estimate'], 
                yerr=[pkg['estimate'] - pkg['ci_lower'], pkg['ci_upper'] - pkg['estimate']],
                fmt='s', color='purple', markersize=6, capsize=2.5,
                capthick=1.2, elinewidth=1.2, label='didimputation', zorder=2)
    
    ax.set_xlabel('Event Time (years relative to flood)')
    ax.set_ylabel(r'Imputed Treatment Effect $\hat{\tau}$')
    ax.set_title('Imputation Estimator Comparison: Manual vs R Package', fontweight='bold')
    ax.legend(loc='upper right', frameon=True)
    
    # Set x-axis based on manual (should be similar)
    all_rels = sorted(set(manual['rel'].tolist() + pkg['rel'].tolist()))
    ax.set_xticks(all_rels)
    ax.set_xticklabels([int(x) for x in all_rels], fontsize=9)
    ax.set_xlim(min(all_rels) - 0.5, max(all_rels) + 0.5)
    
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "fig_eventstudy_imputation_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {GRAPHS_DIR / 'fig_eventstudy_imputation_comparison.png'}")


def plot_event_study_comparison():
    """Plot comparison of TWFE vs Imputation (manual) vs Imputation (package) event studies."""
    print("Creating comprehensive comparison event study plot...")
    
    twfe = pd.read_csv(RESULTS_DIR / "coef_twfe.csv")
    imp_manual = pd.read_csv(RESULTS_DIR / "coef_imputation.csv")
    imp_pkg = pd.read_csv(RESULTS_DIR / "coef_imputation_pkg.csv")
    
    fig, ax = plt.subplots()
    
    # Reference lines
    ax.axhline(y=0, color='black', linewidth=1.5, zorder=1)
    ax.axvline(x=-0.5, color='darkred', linewidth=1.5, linestyle='-', zorder=1)
    
    # TWFE (offset left)
    ax.errorbar(twfe['rel'] - 0.2, twfe['estimate'], 
                yerr=[twfe['estimate'] - twfe['ci_lower'], twfe['ci_upper'] - twfe['estimate']],
                fmt='o', color='steelblue', markersize=5.5, capsize=2,
                capthick=1.1, elinewidth=1.1, label='TWFE', zorder=2)
    
    # Imputation Manual (no offset)
    ax.errorbar(imp_manual['rel'], imp_manual['estimate'], 
                yerr=[imp_manual['estimate'] - imp_manual['ci_lower'], imp_manual['ci_upper'] - imp_manual['estimate']],
                fmt='s', color='darkgreen', markersize=5.5, capsize=2,
                capthick=1.1, elinewidth=1.1, label='Imputation (Manual)', zorder=2)
    
    # Imputation Package (offset right)
    ax.errorbar(imp_pkg['rel'] + 0.2, imp_pkg['estimate'], 
                yerr=[imp_pkg['estimate'] - imp_pkg['ci_lower'], imp_pkg['ci_upper'] - imp_pkg['estimate']],
                fmt='^', color='purple', markersize=5.5, capsize=2,
                capthick=1.1, elinewidth=1.1, label='Imputation (didimputation)', zorder=2)
    
    ax.set_xlabel('Event Time (years relative to flood)')
    ax.set_ylabel('Coefficient (log points)')
    ax.set_title('Event Study Comparison: TWFE vs Imputation Methods', fontweight='bold')
    ax.legend(loc='upper left', frameon=True, fontsize=9)
    
    # Set x-axis based on TWFE (has more points)
    ax.set_xticks(twfe['rel'])
    ax.set_xticklabels([int(x) for x in twfe['rel']], fontsize=9)
    ax.set_xlim(twfe['rel'].min() - 0.5, twfe['rel'].max() + 0.5)
    ax.set_ylim(-0.1, 0.17)
    
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "fig_eventstudy_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {GRAPHS_DIR / 'fig_eventstudy_comparison.png'}")


def plot_bacon_decomposition():
    """Plot Bacon-Goodman decomposition weights and estimates."""
    print("Creating Bacon decomposition plot...")
    
    df = pd.read_csv(TABLES_DIR / "tab_bacon_decomp.csv")
    summary = pd.read_csv(TABLES_DIR / "tab_bacon_summary.csv")
    
    fig, ax = plt.subplots()
    
    # Color and marker by type (4 categories)
    styles = {
        'Treated vs Never Treated': {'c': 'blue', 'marker': 'o', 's': 80},
        'Earlier vs Later Treated': {'c': 'green', 'marker': '^', 's': 40},
        'Later vs Earlier Treated': {'c': 'red', 'marker': 'v', 's': 40},
        'Later vs Always Treated': {'c': 'orange', 'marker': 's', 's': 60}
    }
    
    for type_name, group in df.groupby('type'):
        style = styles.get(type_name, {'c': 'gray', 'marker': 'o', 's': 40})
        ax.scatter(group['weight'], group['estimate'], 
                   c=style['c'], marker=style['marker'], s=style['s'],
                   label=type_name, alpha=0.7, edgecolors='white', linewidth=0.5)
    
    # Overall TWFE line
    overall_twfe = (df['weight'] * df['estimate']).sum()
    ax.axhline(y=overall_twfe, color='black', linestyle='--', 
               linewidth=2, label=f'TWFE = {overall_twfe:.4f}')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8, alpha=0.5)
    
    ax.set_xlabel('Bacon Weight')
    ax.set_ylabel('2×2 DiD Estimate')
    ax.set_title('Bacon-Goodman Decomposition', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, frameon=True)
    
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "fig_bacon_weights.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {GRAPHS_DIR / 'fig_bacon_weights.png'}")
    
    print("\n  Bacon Decomposition Summary:")
    print(summary.to_string(index=False))


def main():
    print("=" * 60)
    print("CREATING PLOTS")
    print("=" * 60)
    
    plot_event_study_twfe()
    plot_event_study_comparison()  # All three methods together
    plot_bacon_decomposition()
    
    print("\n" + "=" * 60)
    print("ALL PLOTS CREATED")
    print("=" * 60)


if __name__ == "__main__":
    main()
