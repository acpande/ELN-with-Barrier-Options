# Reverse Knock-In ELN Monte-Carlo Pricer  
*(Barclays Case Interview Toolkit)*

## Overview
This repository delivers a fully-vectorised Python toolkit that prices and
analyzes a **reverse knock-in equity-linked note** (ELN) on a multi-asset
basket.  
It supports:

* Monte-Carlo pricing (fair value)  
* Delta & Gamma surfaces vs. spot (per-asset **and** basket)  
* Barrier-sensitivity plots
* Pluggable YAML parameter file (`inputs/param.yaml`)  
* Centralised validation & exception handling  

All heavy lifts run in NumPy; one path simulation is re-used for Greek bumps,
making the engine fast enough for **100 k paths × 4 assets** on a laptop.

---

## File Mapping

| File / Dir                | Purpose                                                     |
|---------------------------|-------------------------------------------------------------|
| `main.py`                 | One-click driver – prices & computes Greeks                 |
| `inputs/param.yaml`       | All market & product inputs (edit here, code untouched)     |
| `utils.py`                | Parameter loader, observation-date generator                |
| `exception_handling.py`   | Custom exceptions & validators (matrix PSD, vols, barriers) |
| `mc.py`                   | Vectorised GBM simulator (caches log-paths)                 |
| `reverse_knockin_P1.py`   | Payoff engine for the reverse knock-in ELN                  |
| `pricing.py`              | Orchestrates MC + payoff → discounted fair price            |
| `greeks.py`               | Delta / Gamma calculator & plotting                         |
| `results.py` *(optional)* | Regression-test snapshots (placeholder)                     |
| `tests/` *(optional)*     | Unit tests with fixed RNG seed (not used)                   |



