"""
Flood Insurance Event Study - LaTeX Table Generation
Converts CSV results to publication-quality LaTeX tables.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
TABLES_DIR = BASE_DIR / "tables"
RESULTS_DIR = BASE_DIR / "results"

# Create LaTeX tables directory
LATEX_TABLES_DIR = BASE_DIR / "tables_latex"
LATEX_TABLES_DIR.mkdir(parents=True, exist_ok=True)


def format_number(x, decimals=4):
    """Format number with appropriate precision."""
    if pd.isna(x):
        return "—"
    if isinstance(x, str):
        return x
    if abs(x) < 0.001:
        return f"{x:.6f}"
    return f"{x:.{decimals}f}"


def create_summary_stats_table():
    """Create summary statistics table."""
    print("Creating summary statistics table...")
    
    df = pd.read_csv(TABLES_DIR / "tab_summary_stats.csv")
    
    latex = r"""\begin{table}[htbp]
\centering
\caption{Summary Statistics}
\label{tab:summary_stats}
\begin{tabular}{lr}
\toprule
Statistic & Value \\
\midrule
"""
    
    for _, row in df.iterrows():
        # Escape underscores in LaTeX
        stat = row['Statistic']
        # Total observations
# Unique communities
# Unique states
# Year range
# Treated communities
# Never-treated communities
# Treated observations (D=1)
# Mean ln\_policies
# SD ln\_policies
        if stat in ["Total observations", "Unique states", "Mean ln_policies", "SD ln_policies"]:
            continue
        statistic = str(stat).replace('_', r'\_')
        print(statistic)
        latex += f"{statistic} & {row['Value']} \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    
    with open(LATEX_TABLES_DIR / "tab_summary_stats.tex", "w") as f:
        f.write(latex)
    
    print(f"  Saved: {LATEX_TABLES_DIR / 'tab_summary_stats.tex'}")


def create_bacon_decomposition_table():
    """Create Bacon-Goodman decomposition table."""
    print("Creating Bacon decomposition table...")
    
    df = pd.read_csv(TABLES_DIR / "tab_bacon_summary.csv")
    
    latex = r"""\begin{table}[htbp]
\centering
\caption{Bacon-Goodman Decomposition of TWFE Estimate}
\label{tab:bacon_decomp}
\begin{tabular}{lrrrr}
\toprule
Type of Comparison & $2 \times 2$ DiDs & Weight & Estimate & Contribution \\
\midrule
"""
    
    for _, row in df.iterrows():
        type_name = row['type']
        n_comp = int(row['n_comparisons'])
        weight = format_number(row['total_weight'], 3)
        estimate = format_number(row['weighted_estimate'], 4)
        contrib = format_number(row['contribution'], 4)
        
        latex += f"{type_name} & {n_comp} & {weight} & {estimate} & {contrib} \\\\\n"
    
    # Add overall TWFE
    overall_twfe = (df['total_weight'] * df['weighted_estimate']).sum()
    latex += r"""\midrule
Overall TWFE DiD & 306 & 1.000 & """ + format_number(overall_twfe, 4) + r""" & """ + format_number(overall_twfe, 4) + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
    
    with open(LATEX_TABLES_DIR / "tab_bacon_decomp.tex", "w") as f:
        f.write(latex)
    
    print(f"  Saved: {LATEX_TABLES_DIR / 'tab_bacon_decomp.tex'}")


def create_att_comparison_table():
    """Create ATT comparison table."""
    print("Creating ATT comparison table...")
    
    df = pd.read_csv(TABLES_DIR / "tab_att_comparison.csv")
    
    latex = r"""\begin{table}[htbp]
\centering
\caption{Average Treatment Effect on the Treated (ATT): Manual vs Package Implementation}
\label{tab:att_comparison}
\begin{tabular}{lcc}
\toprule
Method & ATT Estimate & Standard Error \\
\midrule
"""
    
    for _, row in df.iterrows():
        method = row['Method']
        att = format_number(row['ATT'], 4)
        se = format_number(row['SE'], 4)
        
        latex += f"{method} & {att} & ({se}) \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    
    with open(LATEX_TABLES_DIR / "tab_att_comparison.tex", "w") as f:
        f.write(latex)
    
    print(f"  Saved: {LATEX_TABLES_DIR / 'tab_att_comparison.tex'}")


def create_coefficient_comparison_table():
    """Create table comparing selected event study coefficients across methods."""
    print("Creating coefficient comparison table...")
    
    twfe = pd.read_csv(RESULTS_DIR / "coef_twfe.csv")
    imp_manual = pd.read_csv(RESULTS_DIR / "coef_imputation.csv")
    imp_pkg = pd.read_csv(RESULTS_DIR / "coef_imputation_pkg.csv")
    
    # Show years 0, 1, then skip to 8, 9
    selected_rels = [0, 1, '...', 8, 9]
    
    latex = r"""\begin{table}[htbp]
\centering
\caption{Event Study Coefficients: Comparison Across Methods}
\label{tab:coef_comparison}
\begin{tabular}{cccc}
\toprule
Event Time & TWFE & Manual Imputation & \texttt{didimputation} \\
\midrule
"""
    
    for rel in selected_rels:
        # Handle the "..." row
        if rel == '...':
            latex += r"$\vdots$ & $\vdots$ & $\vdots$ & $\vdots$ \\" + "\n"
            continue
        
        # Get coefficients from each method
        twfe_row = twfe[twfe['rel'] == rel]
        imp_manual_row = imp_manual[imp_manual['rel'] == rel]
        imp_pkg_row = imp_pkg[imp_pkg['rel'] == rel]
        
        # Format as estimate (SE)
        if len(twfe_row) > 0:
            twfe_val = f"{format_number(twfe_row.iloc[0]['estimate'], 4)}"
            twfe_se = f"({format_number(twfe_row.iloc[0]['std_error'], 4)})"
        else:
            twfe_val = "—"
            twfe_se = ""
        
        if len(imp_manual_row) > 0:
            imp_m_val = f"{format_number(imp_manual_row.iloc[0]['estimate'], 4)}"
            imp_m_se = f"({format_number(imp_manual_row.iloc[0]['std_error'], 4)})"
        else:
            imp_m_val = "—"
            imp_m_se = ""
        
        if len(imp_pkg_row) > 0:
            imp_p_val = f"{format_number(imp_pkg_row.iloc[0]['estimate'], 4)}"
            imp_p_se = f"({format_number(imp_pkg_row.iloc[0]['std_error'], 4)})"
        else:
            imp_p_val = "—"
            imp_p_se = ""
        
        latex += f"$t={rel}$ & {twfe_val} & {imp_m_val} & {imp_p_val} \\\\\n"
        latex += f" & {twfe_se} & {imp_m_se} & {imp_p_se} \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""
    
    with open(LATEX_TABLES_DIR / "tab_coef_comparison.tex", "w") as f:
        f.write(latex)
    
    print(f"  Saved: {LATEX_TABLES_DIR / 'tab_coef_comparison.tex'}")


def main():
    print("=" * 60)
    print("CREATING LATEX TABLES")
    print("=" * 60)
    
    create_summary_stats_table()
    create_bacon_decomposition_table()
    create_att_comparison_table()
    create_coefficient_comparison_table()
    
    print("\n" + "=" * 60)
    print("ALL LATEX TABLES CREATED")
    print("=" * 60)


if __name__ == "__main__":
    main()
