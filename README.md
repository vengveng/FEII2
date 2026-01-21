# FEII — Replication Code (Problem Set 2)

This repository contains the code used to process flood insurance data, run the difference-in-differences specifications in **R** and **Python**, and generate the tables and figures used in `report.pdf`.

## Data requirements

All data files are included in this repository under `data/raw/`. No external data is required.

## Running the code (must be executed in order)

The scripts are numbered intentionally and should be run sequentially:

1. **`1_process_data.py`**  
   Performs all data processing. This script ingests the raw flood insurance dataset, constructs treatment indicators and relative time variables, applies binning to event time endpoints, and writes processed outputs to `data/processed/` for downstream use.

2. **`2_analysis.R`**  
   Runs all core econometric analysis in R: TWFE event study (part b), manual imputation estimator (part d), and package-based imputation using `didimputation` (part e). Regression outputs and ATT comparison tables are saved to `results/` and `tables/`.

3. **`3_bacon_decomp.py`**  
   Implements the Bacon-Goodman decomposition (part c) using closed-form formulas in Python for computational speed. Outputs decomposition weights and $2 \times 2$ DiD estimates to `tables/`.

4. **`4_create_plots.py`**  
   Generates all event study plots (TWFE, imputation methods, Bacon decomposition) and saves publication-quality figures to `graphs/`. This script performs no analysis—only visualization.

5. **`5_tables.py`**  
   Generates LaTeX tables from the CSV results produced by earlier steps. Outputs formatted tables to `tables_latex/`. This script performs no analysis—only formatting.

If anything in the pipeline is unclear or fails to run, feel free to contact me.
