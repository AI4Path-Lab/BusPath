# BusPath

Simulation and analysis code for **Stochastic Feasibility Model for Financing Artificial Intelligence in Rural Pathology Under Medicare Reimbursement Constraints**.

## Overview

This repository contains the Python implementation of a stochastic financial feasibility model evaluating whether AI-assisted digital pathology can self-finance under existing U.S. Medicare Physician Fee Schedule and Critical Access Hospital (CAH) cost-based reimbursement rules. The model allocates AI-released urban pathologist capacity sequentially between rural CAH demand and organic urban growth, evaluates negotiated incremental revenue-sharing contracts (15%–35%), and runs 50,000 Monte Carlo institutional draws (NumPy default RNG, seed `42`) alongside deterministic scenario grids, sensitivity analyses, and five-year net present value (NPV) calculations.

## Repository Contents

* **`BUSPATH.py`** — Primary script (revision v6) that reproduces all results, tables, and figures reported in the manuscript.
* **`AI_Pathology_Model.py`** — Earlier model version retained for reference.

## Requirements

* Python 3.9+
* `numpy`
* `scipy`
* `matplotlib`

Install the required packages with:

```bash
pip install numpy scipy matplotlib
```

## Reproducing the Results

Clone the repository and run `BUSPATH.py`:

```bash
git clone https://github.com/AI4Path-Lab/BusPath.git
cd BusPath
python BUSPATH.py
```

Running `BUSPATH.py` directly reproduces all deterministic scenario grids, analytical contract intervals, 50,000-draw Monte Carlo outputs, sensitivity analyses, and figures reported in the manuscript.

## Data Sources

All model inputs are derived from publicly available federal payment rules and published literature; no patient-level data, protected health information, or insurance claims data are used. Medicare professional-component rates are derived from the publicly available Centers for Medicare & Medicaid Services (CMS) Medicare Physician and Other Practitioners dataset (CY2019), accessible at <https://data.cms.gov>.

## Authors & Contact

**Ishan H. Patel**, **Alejandro Leyva**, and **Muhammad Khalid Khan Niazi**\
AI4Path Lab, Pelotonia Research Center\
The Ohio State University Wexner Medical Center\
Columbus, OH, USA

For questions regarding the code or manuscript, please contact Alejandro Leyva at `Alejandro.Leyva@osumc.edu`.

## 
