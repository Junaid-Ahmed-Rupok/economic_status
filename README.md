<p align="center">
  <img src="assets/hero.gif" width="100%" alt="A rotating globe inside a banknote rosette. Countries are coloured from blue to gold by their predicted chance of being high income.">
</p>

<p align="center">
  <a href="https://github.com/Junaid-Ahmed-Rupok/economic_status/actions/workflows/ci.yml"><img src="https://github.com/Junaid-Ahmed-Rupok/economic_status/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3C8DD0" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/data-World%20Bank%202026-C98A1B" alt="World Bank data, 2026">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-51616B" alt="MIT license"></a>
</p>

# Economic Status

**Can a model tell that a country is rich if it is never allowed to see any money?**

The World Bank calls a country *high income* when its gross national income (GNI) per person passes a fixed line, $13,935 for 2024. This project hides income, output, prices and spending, and shows the model only how people live: how long, in what jobs, with what schooling, water, doctors and internet.

It still gets the answer right for about nine countries in ten. The interesting part is where it gets it wrong.

## Its mistakes had a habit of coming true

![In 2010 the model gave Russia, Latvia and Bulgaria more than a 50% chance of being high income. All three were below the line then and above it by 2024.](assets/backtest.png)

Rewind to 2010 and give the model only data from that year or earlier. Among the 135 countries still below the high-income line, it put exactly three above 50%: Russia, Latvia and Bulgaria. All three have since crossed it. Bulgaria is the striking one, since its income was only 57% of the high-income line.

In total 14 of those 135 countries crossed by 2024 or 2025, and the model had 6 of its top 10 right.

**The catch:** simply ranking countries by their 2010 income does slightly better, with an area under the ROC curve (AUC) of 0.92 against 0.94. The model recovers most of that signal without seeing income, but it does not beat it. [The same test from every starting year, 2006 to 2015](docs/MODEL_CARD.md#backtest) says so too.

## Where life and income disagree

![Scatter plot of income against predicted probability. Belarus, Argentina, Montenegro and China look rich but are below the line. Guyana, Nauru, Panama and Antigua and Barbuda are above it but do not look it.](assets/surprises.png)

- **Top left:** Belarus, Argentina, China and Montenegro have the profile of high-income countries without the income.
- **Bottom right:** Guyana and Nauru are above the line, but the way people live there does not resemble other rich countries. Guyana's income surged after offshore oil production began in 2019.

## How well does it work?

Tested on 187 countries with 10 rounds of 5-fold cross-validation. Every model sees identical folds.

| Model | ROC AUC | Average precision | Balanced accuracy | Log loss (lower is better) |
|---|---|---|---|---|
| Majority class | 0.500 | 0.342 | 0.500 | 0.643 |
| **Logistic regression** (selected) | 0.968 | 0.953 | 0.909 | 0.239 |
| Decision tree | 0.901 | 0.834 | 0.849 | 2.162 |
| AdaBoost | 0.966 | 0.951 | 0.897 | 0.334 |
| Random forest | 0.966 | 0.953 | 0.906 | 0.230 |
| XGBoost | 0.966 | 0.954 | 0.901 | 0.231 |

Logistic regression ties with the complex models, so the **one-standard-error rule** picks it: when scores are statistically level, take the simplest. That buys exact explanations and a model small enough to run in a browser.

Scoring each country only with models that never saw it gives an AUC of 0.967 (95% interval 0.940 to 0.988), with 17 mistakes in 187 countries.

## What the model pays attention to

![Coefficients with bootstrap intervals. Farm jobs and vulnerable employment point away from high income. Carbon dioxide per person, life expectancy and broadband point towards it.](assets/drivers.png)

The structure of work matters most. Hollow markers are indicators whose direction is not stable under resampling. These are associations: raising emissions would not make a country rich.

Any country can be taken apart the same way. Here is Bangladesh:

![Contribution of each indicator to Bangladesh's score. Farm jobs and vulnerable employment push it down most, while drinking water and life expectancy push it up.](assets/bangladesh.png)

## Explore it yourself

![The explorer: a globe beside a country picker and sliders.](assets/explorer.png)

Pick a country, move the sliders and watch the model change its mind. It is a static page with no server: the browser repeats the Python model's calculation exactly. Clone the repository and open [`docs/index.html`](docs/index.html).

## Why version 2 exists

Version 1 of this project reported 98.3% accuracy. Auditing it showed that the number meant nothing.

![Every region in the version 1 data has a single institutional strength value, and one cut-off on it separates the developed rows.](assets/audit.png)

| What version 1 appeared to be | What the audit found |
|---|---|
| World Bank data | Values that cannot be real, such as a Singapore of 115,000 people |
| 150 countries | 150 rows, but only 54 distinct countries |
| 98.3% accuracy | One column holds a single value per region. A single cut-off on it scores 98.7% |
| Reliable on new data | It found 1 of the 3 developed rows in its own test set |

Version 2 starts again from real data and turns each of those failures into an automated test. The [full audit](docs/AUDIT.md) can be reproduced from the original file.

## How it is built

```mermaid
flowchart TB
    subgraph data[Data]
        direction LR
        A[World Bank indicators] --> B[Check ranges and duplicates] --> C[Snapshot with checksums]
    end
    subgraph model[Model]
        direction LR
        D[Country profiles, no future data] --> E[Benchmark on identical folds] --> F[Simplest model within 1 SE]
    end
    subgraph evidence[Evidence]
        direction LR
        G[Held-out scores] ~~~ H[Backtests 2006 to 2015] ~~~ I[Explanations]
    end
    subgraph outputs[Outputs]
        direction LR
        J[Figures and tested README] ~~~ K[Streamlit dashboard] ~~~ L[Browser explorer]
    end
    data --> model --> evidence --> outputs
    classDef node fill:#0C2130,stroke:#C98A1B,color:#EAF1EC
    class A,B,C,D,E,F,G,H,I,J,K,L node
    classDef stage fill:#1E3A4B,stroke:#51616B,color:#EAF1EC
    class data,model,evidence,outputs stage
```

Decisions worth a look:

- **Leakage is banned by a test.** The label comes from income, so [a test](tests/test_project.py) fails if any money-denominated series becomes a feature.
- **The past cannot see the future.** Another test corrupts every value after 2010 and checks that the 2010 profiles do not move.
- **One odd number cannot decide a country.** Palau's carbon dioxide per person is far above any other country's, so each indicator's influence is capped at three standard deviations.
- **Bad source data is masked in the open.** Fiji's mobile subscriptions jump from 112 to 574 per 100 people in two years. The exclusion is [written down in the configuration](src/economic_status/config.py), not hidden in a notebook.
- **The numbers on this page are tested.** The build fails if this README drifts from [`metrics.json`](reports/metrics.json).

## Run it

```bash
git clone https://github.com/Junaid-Ahmed-Rupok/economic_status.git
cd economic_status
pip install -e ".[app,dev]"

economic-status explain Bangladesh     # one country, explained
economic-status run                    # rebuild every number and figure (about 2 minutes)
economic-status refresh                # download the latest World Bank data
streamlit run app/streamlit_app.py     # dashboard
pytest                                 # tests
```

The data snapshot is included, so everything except `refresh` works offline.

```
src/economic_status/   data, modelling, backtest, audit, figures, command line
app/                   Streamlit dashboard
docs/                  browser explorer, model card, audit
data/                  World Bank snapshot, checksums, and the version 1 dataset
reports/               metrics and per-country predictions
tests/                 data, leakage, modelling and README checks
```

## Limits

- There are only 187 countries and 64 are high income, so small differences between models are noise.
- "High income" is a line on a continuous scale. Argentina and China sit just under it.
- The World Bank revises history. Backtests use today's version of past data, not what was published at the time.
- Countries missing more than five indicators are left out, and those are mostly very small economies.
- This is a study of patterns, not policy or investment advice. The [model card](docs/MODEL_CARD.md) has more.

## Credits

Data: World Bank, World Development Indicators ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), through the [Open Numbers](https://github.com/open-numbers/ddf--open_numbers--world_development_indicators) mirror. Map: [Natural Earth](https://www.naturalearthdata.com/). Code: [MIT](LICENSE).

**Sarder Junaid Ahmed** · [GitHub](https://github.com/Junaid-Ahmed-Rupok) · [LinkedIn](https://www.linkedin.com/in/sarder-junaid-ahmed-059b68240/) · [Portfolio](https://junaid-ahmed-rupok.github.io/My-World/) · junaidahmedrupok@gmail.com
