# ==============================================================================
# Flood Insurance Event Study - R Analysis
# Parts (b), (d), (e): TWFE Event Study, Imputation Estimator, ATT Comparison
# Note: Bacon decomposition (part c) is done in Python for speed
# ==============================================================================

rm(list = ls())

# --- Packages ---
for (pkg in c("data.table", "fixest", "didimputation")) {
  if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org")
    library(pkg, character.only = TRUE)
  }
}

# --- Paths ---
base_dir <- if (length(commandArgs(trailingOnly = FALSE)) > 0) {
  file_arg <- grep("--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
  if (length(file_arg) > 0) dirname(normalizePath(sub("--file=", "", file_arg))) else getwd()
} else getwd()

# --- Load data ---
cat("Loading data...\n")
df <- fread(file.path(base_dir, "data/processed/analysis_data.csv"))
config <- fread(file.path(base_dir, "data/processed/config.csv"))

CLUSTER_VAR <- config$CLUSTER_VAR
FE_SPEC <- config$FE_SPEC
OMIT_REL <- config$OMIT_REL

dir.create(file.path(base_dir, "results"), showWarnings = FALSE)
dir.create(file.path(base_dir, "tables"), showWarnings = FALSE)

# ==============================================================================
# PART (b): TWFE Event Study
# ==============================================================================
cat("\n=== PART (b): TWFE Event Study ===\n")

w_cols <- grep("^W_", names(df), value = TRUE)
fe <- if (FE_SPEC == "state_year") "id_num + state_year" else "id_num + year"
formula_twfe <- as.formula(paste0("ln_policies ~ ", paste(w_cols, collapse = " + "), " | ", fe))

twfe_model <- feols(formula_twfe, data = df, cluster = CLUSTER_VAR)

# Extract and save coefficients
twfe_coefs <- data.table(
  term = names(coef(twfe_model)),
  estimate = coef(twfe_model),
  std_error = se(twfe_model)
)
twfe_coefs[, rel := sapply(term, function(t) {
  if (grepl("W_neg", t)) -as.numeric(gsub("W_neg", "", t))
  else as.numeric(gsub("W_", "", t))
})]
twfe_coefs <- rbind(twfe_coefs, 
                    data.table(term = "W_ref", estimate = 0, std_error = 0, rel = OMIT_REL))
twfe_coefs[, `:=`(ci_lower = estimate - 1.96 * std_error,
                   ci_upper = estimate + 1.96 * std_error)]
setorder(twfe_coefs, rel)

fwrite(twfe_coefs, file.path(base_dir, "results/coef_twfe.csv"))
cat("Saved: results/coef_twfe.csv\n")

# Also report baseline TWFE DiD (single coefficient)
twfe_did <- feols(ln_policies ~ D | id_num + year, data = df, cluster = CLUSTER_VAR)
cat(sprintf("Baseline TWFE DiD: %.4f (SE: %.4f)\n", coef(twfe_did)["D"], se(twfe_did)["D"]))

# ==============================================================================
# PART (d): Imputation Estimator By Hand
# ==============================================================================
cat("\n=== PART (d): Imputation Estimator ===\n")

df_omega0 <- df[D == 0]
df_omega1 <- df[D == 1]
cat(sprintf("Omega_0: %d obs, Omega_1: %d obs\n", nrow(df_omega0), nrow(df_omega1)))

# Step 1: Fit on untreated
fe_model <- feols(ln_policies ~ 1 | id_num + state_year, data = df_omega0)
fe_unit <- fixef(fe_model)$id_num
fe_sy <- fixef(fe_model)$state_year

# Step 2: Impute counterfactuals
df_omega1[, lambda_hat := fe_unit[as.character(id_num)]]
df_omega1[, gamma_hat := fe_sy[as.character(state_year)]]
df_omega1[, tau_hat := ln_policies - lambda_hat - gamma_hat]

cat(sprintf("Mean tau_hat: %.4f\n", mean(df_omega1$tau_hat, na.rm = TRUE)))

# Step 3: Event study on tau_hat - estimate mean tau_hat at each relative time
df_omega1_clean <- df_omega1[!is.na(tau_hat) & !is.na(rel_binned) & rel_binned >= 0]

imp_model <- feols(tau_hat ~ 0 + i(rel_binned), 
                   data = df_omega1_clean, 
                   cluster = CLUSTER_VAR)

# Extract coefficients
imp_coefs <- data.table(term = names(coef(imp_model)), estimate = coef(imp_model),
                        std_error = se(imp_model))
imp_coefs[, rel := as.numeric(gsub("rel_binned::", "", term))]
imp_coefs[, `:=`(ci_lower = estimate - 1.96 * std_error,
                  ci_upper = estimate + 1.96 * std_error)]
setorder(imp_coefs, rel)

fwrite(imp_coefs, file.path(base_dir, "results/coef_imputation.csv"))
cat("Saved: results/coef_imputation.csv\n")

fwrite(df_omega1[, .(id_num, year, state, rel, tau_hat)], 
       file.path(base_dir, "data/processed/tau_hat.csv"))

# ==============================================================================
# PART (e): Imputation Estimator with R Package (didimputation)
# ==============================================================================
cat("\n=== PART (e): Imputation Estimator with R Package ===\n")

# Run didimputation for event study
# didimputation with horizon=TRUE returns a data frame directly
pkg_result <- did_imputation(
  data = as.data.frame(df),
  yname = "ln_policies",
  gname = "g",
  tname = "year",
  idname = "id_num",
  first_stage = ~ 0 | id_num + state_year,
  horizon = TRUE,  # Returns data frame with all relative time periods
  cluster_var = CLUSTER_VAR
)

# Convert to data.table and rename columns
pkg_coefs <- as.data.table(pkg_result)
setnames(pkg_coefs, 
         old = c("term", "estimate", "std.error", "conf.low", "conf.high"),
         new = c("rel", "estimate", "std_error", "ci_lower", "ci_upper"))

# Convert rel to numeric (it's the horizon/relative time)
pkg_coefs[, rel := as.numeric(rel)]
setorder(pkg_coefs, rel)

fwrite(pkg_coefs, file.path(base_dir, "results/coef_imputation_pkg.csv"))
cat("Saved: results/coef_imputation_pkg.csv\n")

# Compute ATT for comparison
att_hand <- mean(df_omega1$tau_hat, na.rm = TRUE)
se_hand <- se(feols(tau_hat ~ 1, data = df_omega1[!is.na(tau_hat)], cluster = CLUSTER_VAR))

# Package ATT (overall average treatment effect on treated)
# Get the overall ATT by running without horizon parameter
pkg_result_att <- did_imputation(
  data = as.data.frame(df),
  yname = "ln_policies",
  gname = "g",
  tname = "year",
  idname = "id_num",
  first_stage = ~ 0 | id_num + state_year,
  cluster_var = CLUSTER_VAR
)

# Without horizon, it also returns a data frame with a single row
pkg_result_att_dt <- as.data.table(pkg_result_att)
att_pkg <- pkg_result_att_dt$estimate[1]
se_pkg <- pkg_result_att_dt$std.error[1]

comparison <- data.table(
  Method = c("Manual (naive SE)", "R Package (proper SE)"),
  ATT = c(att_hand, att_pkg),
  SE = c(se_hand, se_pkg)
)
fwrite(comparison, file.path(base_dir, "tables/tab_att_comparison.csv"))
cat("Saved: tables/tab_att_comparison.csv\n")
print(comparison)

cat("\n=== R ANALYSIS COMPLETE ===\n")
cat("Note: Run bacon_decomp.py for Part (c) Bacon-Goodman decomposition\n")
