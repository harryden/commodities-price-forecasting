# commodities-price-forecasting

Commodity price forecasting with random walk, ARIMA and GARCH.

[Report](docs/project_report.pdf)

TMS088, Chalmers, 2025, group project

## What This Does

- [notebooks](notebooks): Experiment comparing random walk and ARIMA on one price series.
- [src](src): Models, evaluation and plots.
- [data](data): Price series from the course.

## Build and Run

```bash
pip install pandas numpy scipy statsmodels arch matplotlib tqdm jupyter
```

```bash
jupyter notebook notebooks/experiment.ipynb
```
