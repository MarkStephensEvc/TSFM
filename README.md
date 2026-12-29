# Forecasting Australian EV sales with foundation models

Monthly forecasts of new electric vehicle sales in Australia, six months ahead. The project compares zero-shot foundation models (Chronos-3, TimesFM-3, TimeGPT) with classical models (ARIMA, ARIMAX, SARIMA) and with AEMO's published EV projections. It uses a rolling-origin backtest, a held-out test year and a decision framework that weighs evidence alongside business factors. It also includes a design for running the chosen model as a monthly Azure pipeline, with AI agents that collect new data and an evaluation agent that checks their work.

![Chosen model's forecast over actual sales](docs/forecast.png)
<!-- TODO: save the forecast chart as docs/forecast.png -->

## Key findings

- **A foundation model leads overall.** Chronos-3 had the best score when validation and test are pooled (WQL 0.185 against 0.210 for the best classical model), with the best-calibrated intervals.
- **Text notes help a little, through a workaround.** Chronos-3 can take natural-language notes about events, such as policy changes and model launches. Passing notes switches off four of the model's built-in settings, which costs more accuracy than the notes add. The chosen model adds the notes' measured effect to the native forecast instead, and was never worse than plain Chronos-3.
- **Every model under-forecast the 2026 fuel shock.** After the Strait of Hormuz closure, sales stepped up to a new level. All models, AEMO included, forecast too low (pooled bias −9% to −38%). ARIMAX, which adapts fastest, ranked first on the test year after ranking near last on validation.
- **Rank flips are explained, not acted on.** The model was chosen on validation, before the test was run. The test year's job was to set expectations, not to pick a different model.

## Results

Pooled over all 25 origins (19 validation, 6 test). Lower WQL and MASE are better. An 80% interval should cover about 70–90% of actuals.

| Model | Kind | WQL | MASE | Coverage (80%) | Bias |
|---|---|---|---|---|---|
| **Chronos-3 (native, +notes effect)** (chosen) | foundation | **0.185** | **1.144** | 0.73 | −21% |
| Chronos-3 (native, no delivery cycles) | foundation | 0.190 | 1.156 | 0.71 | −21% |
| Chronos-3 (native) | foundation | 0.191 | 1.167 | 0.69 | −22% |
| TimesFM-3 (no delivery cycles) | foundation | 0.198 | 1.181 | 0.56 | −20% |
| Chronos-3 + notes | foundation | 0.200 | 1.253 | 0.71 | −25% |
| ARIMAX | classical | 0.210 | 1.330 | 0.45 | −29% |
| AEMO projections | external | 0.238 | 1.444 | 0.69 | −9% |
| SARIMA | classical | 0.241 | 1.459 | 0.69 | −21% |
| TimeGPT (zero-shot) | foundation | 0.243 | 1.519 | 0.65 | −30% |
| ARIMA | classical | 0.260 | 1.591 | 0.62 | −23% |
| Seasonal naive | benchmark | 0.399 | 1.789 | 0.00 | −38% |

**On validation (Dec 2023–Jun 2025),** three Chronos-3 variants tied at WQL 0.126. The chosen variant had a slightly better MASE (0.572) and coverage (0.86). TimesFM-3 had the best WQL (0.103), but it was ruled out: its intervals were overconfident (coverage 0.65), and its licence is non-commercial.

**On the test year (Dec 2025–May 2026 origins, scored to Nov 2026),** the chosen model beat seasonal naive (WQL 0.247 against 0.594), but under-forecast by about a third during the fuel shock. The test was run before the final choice and then rerun, so its scores are somewhat optimistic.

## Method

| Step | What it does |
|---|---|
| Target and covariates | Monthly new EV sales (`ev`), with calendar flags (end of financial year, December, January), Tesla and BYD delivery cycles, and total car sales, all built origin by origin so nothing leaks from the future |
| Folds | Rolling origins with a 6-month horizon. Classical models use a 24-month window; foundation models use the full context from 2021 |
| Models | Seasonal naive; ARIMA, ARIMAX and SARIMA (skforecast); Chronos-3 and TimesFM-3 (skforecast and native pipelines); Chronos-3 with event notes; TimeGPT; AEMO's EV fleet projections, converted to monthly new sales |
| Event notes | A hand-curated events file (`events_v2.csv`), with an inclusion policy and wording rules. Each origin's notes are translated once by Claude on Amazon Bedrock into Chronos-3 statements, then cached |
| Scoring | WQL (weighted quantile loss) over the 10%, 50% and 90% quantiles; MASE; 80% interval coverage; bias; per-horizon bands |
| Decision | Benchmarks first, hard limits (licence, data governance, calibration), a block bootstrap of the differences, then business factors (cost of errors, upkeep, running cost, fallback), recorded before the test |

### The AEMO benchmark

AEMO publishes projections of the EV fleet by financial year in each Inputs, Assumptions and Scenarios Report (IASR). Each origin uses only the latest release published by that date, and never mixes releases. New sales are the difference in fleet size between consecutive financial years, spread across months by the seasonal pattern in the history.

## Deployment design

![Monthly pipeline](docs/pipeline.png)
<!-- TODO: export the pipeline diagram from the tutorial as docs/pipeline.png -->

The chosen model runs as an Azure Function on a monthly timer (Flex Consumption):

1. A **sales agent** (LangChain with Tavily search) finds last month's published figures and returns a Pydantic record.
2. Pydantic and code checks validate the record. An **evaluation agent** then opens each cited source and confirms the numbers. If it rejects the record, it sends feedback, and the sales agent retries, for up to three rounds.
3. If the model uses notes, an **events agent** searches for new events in the forecast horizon. Each event goes through the same checks and review.
4. Approved data is appended in Azure Blob Storage. Rejected data goes to quarantine: a bad sales record stops the run, while a bad event doesn't.
5. The model forecasts the next 6 months, and the results are written back to Blob Storage.
6. A **Shiny dashboard**, in Docker on Azure Container Apps, reads the forecasts.

MLOps: a frozen `model_config.json`, monitoring of forecast accuracy and drift, MLflow experiment tracking, pytest, and CI/CD through GitHub Actions with OIDC.

## Repository structure

<!-- TODO: adjust to match the repository -->

```text
├── notebooks/
│   └── ev_forecast_evaluation.ipynb   # data, folds, models, scoring, decision, test
├── data/
│   ├── events_v2.csv                  # event notes for Chronos-3
│   └── aemo_ev_projections.csv        # AEMO IASR projections, by release
├── ev-forecast/                       # Azure Function: the monthly pipeline
│   ├── function_app.py
│   ├── model_config.json              # the frozen model choice
│   └── pipeline/                      # storage, features, ingest, events, evaluate, forecast, monitor, run
├── dashboard/                         # Shiny app and Dockerfile
├── tests/
├── docs/                              # figures
├── requirements.txt
└── .env.example
```

## Getting started

1. **Install:** Python 3.12, then `pip install -r requirements.txt`.
2. **Set credentials:** copy `.env.example` to `.env` and fill it in. `.env` is in `.gitignore`, so never commit it.

   | Variable | For |
   |---|---|
   | `HF_TOKEN` | Downloading model weights from Hugging Face |
   | `NIXTLA_API_KEY` | TimeGPT |
   | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_MAX_ATTEMPTS` | Amazon Bedrock, for translating the event notes |

3. **Run the notebook** from top to bottom. Each model's backtest is saved as a checkpoint, so a rerun reloads finished models instead of forecasting them again.
4. **Leave the test alone:** the test section runs once and writes a lock file. Don't delete it to rerun the test.

## Licences and data

- **Chronos-3** is Apache 2.0.
- **TimesFM-3's weights are non-commercial.** It's included for comparison only.
- **TimeGPT sends your data to Nixtla's API.** Check your data governance before using it.
- **The Bedrock translator** sends the event notes to Amazon Bedrock. Only the notes are sent, not the sales data.
- **Sales data:** <!-- TODO: name the sources and whether they can be shared. If not, describe the expected schema here instead. -->
- **AEMO projections** are from AEMO's published IASR workbooks.

## Limitations and next steps

- **Shocks:** the main weakness is under-forecasting after a structural shift. The planned fixes are:
  - intercept correction from recent errors;
  - adaptive conformal intervals;
  - a blend with ARIMAX;
  - a fuel price covariate.
- **Forward evaluation:** the test year has been seen, so the real evidence comes from new months. From December 2026, the chosen model runs as champion, with challengers in shadow and a promotion rule written in advance.
- **Possible leaks:** two still need checking. `total_cars` needs a leak check, and the foundation models' pretraining may overlap with this period.
