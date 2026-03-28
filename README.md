# Baseload Optimization: Solar + Wind Asset Combination

## Task
Find the most efficient solar + wind asset combination that simulates
a baseload profile, with no more than 10% of production above baseload curtailed.

## Quick Start
```bash
python3 main.py
```
Outputs are saved to `output/`.

## Project Structure
```
├── main.py                    # entry point — runs full analysis
├── src/
│   ├── data_loader.py         # loads and normalizes solar CSV + wind XLSX
│   ├── optimizer.py           # baseload optimization engine
│   ├── statistical.py         # yearly stability, seasonal, sensitivity
│   └── visualizations.py      # all chart generation
├── output/                    # generated charts (10 PNGs)
└── pyproject.toml             # dependencies
```

## Key Results
- **Optimal ratio:** 50% solar / 50% wind (by installed capacity)
- **Baseload level:** 21.65 MW for 58.3 MW total capacity
- **Curtailment:** 10.0% (at constraint boundary)
- **Year-over-year:** Stable at 21.74 ± 0.28 MW (95% CI: [21.04, 22.44])
- **Complementarity:** Pearson r = -0.159, p < 10⁻¹⁴⁹

## Dependencies
- Python 3.11+
- pandas, numpy, scipy, matplotlib, openpyxl
