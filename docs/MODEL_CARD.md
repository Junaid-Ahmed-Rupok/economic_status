# Model card

## Summary

| | |
|---|---|
| Task | Estimate the probability that a country is high income, using no monetary information |
| Model | Logistic regression (L2, C = 0.1) after median imputation, standardisation and a ±3 standard deviation cap |
| Data | 187 countries, World Bank World Development Indicators, reference year 2024 |
| Label | Gross national income (GNI) per capita, Atlas method, above $13,935 |
| Author | Sarder Junaid Ahmed |

**Intended use:** teaching, exploration and methodology. **Not for** aid allocation, lending, investment or any decision about a country.

## Evaluation

![Calibration curve and confusion matrix](../assets/evaluation.png)

Held-out predictions, averaged over 10 rounds of 10-fold cross-validation:

| Metric | Value |
|---|---|
| ROC AUC | 0.967 (95% bootstrap interval 0.940 to 0.988) |
| Average precision | 0.950 |
| Accuracy | 90.9% (always guessing "not high" gives 65.8%) |
| Balanced accuracy | 90.1% |
| Brier score | 0.067 |

Probabilities are slightly cautious: they sit closer to 50% than the outcomes justify, which is expected from a regularised model.

![Benchmark of candidate models](../assets/benchmark.png)

Hyperparameters were fixed rather than tuned, because 187 rows cannot support an honest search as well. Selection uses log loss and the one-standard-error rule. The standard error divides by the number of folds, not folds times repeats, because repeats reuse the same countries.

## Backtest

![Backtest quality by starting year](../assets/backtest_years.png)

For each starting year the model is trained on that year alone. Countries below the line are then ranked by held-out probability and compared with who had crossed it by 2024 or 2025.

| Start | Below the line | Crossed later | AUC, model | AUC, income | Top 10 hits, model | Top 10 hits, income |
|---|---|---|---|---|---|---|
| 2006 | 136 | 16 | 0.92 | 0.91 | 8 | 7 |
| 2007 | 134 | 14 | 0.94 | 0.92 | 8 | 7 |
| 2008 | 132 | 12 | 0.93 | 0.94 | 7 | 6 |
| 2009 | 133 | 12 | 0.93 | 0.93 | 6 | 6 |
| 2010 | 135 | 14 | 0.92 | 0.94 | 6 | 7 |
| 2011 | 133 | 13 | 0.91 | 0.95 | 5 | 7 |
| 2012 | 130 | 10 | 0.88 | 0.94 | 4 | 5 |
| 2013 | 129 | 9 | 0.87 | 0.94 | 3 | 5 |
| 2014 | 130 | 9 | 0.86 | 0.94 | 4 | 5 |
| 2015 | 129 | 7 | 0.86 | 0.94 | 4 | 4 |

Income is the stronger predictor from 2008 onwards. With 7 to 16 countries crossing per window, and windows that overlap, these figures are uncertain and not independent. For 2010 the 95% interval is 0.83 to 0.98 for the model and 0.88 to 0.98 for income.

## Inputs

Each value is the latest observation from the reference year or the five years before it.

| Indicator | Unit | Series |
|---|---|---|
| Life expectancy | years | `sp_dyn_le00_in` |
| Infant mortality | per 1,000 births | `sp_dyn_imrt_in` |
| Fertility | births per woman | `sp_dyn_tfrt_in` |
| Population aged 65+ | % | `sp_pop_65up_to_zs` |
| Urban population | % | `sp_urb_totl_in_zs` |
| Electricity access | % | `eg_elc_accs_zs` |
| Internet users | % | `it_net_user_zs` |
| Fixed broadband | per 100 people | `it_net_bbnd_p2` |
| Mobile subscriptions | per 100 people | `it_cel_sets_p2` |
| Tertiary enrolment | % gross | `se_ter_enrr` |
| Jobs in agriculture | % | `sl_agr_empl_zs` |
| Vulnerable employment | % | `sl_emp_vuln_zs` |
| CO₂ per person | tonnes | `en_ghg_co2_pc_ce_ar5` |
| Basic drinking water | % | `sh_h2o_basw_zs` |
| Renewable energy use | % | `eg_fec_rnew_zs` |
| Physicians | per 1,000 people | `sh_med_phys_zs` |
| Women in the labour force | % of women 15+ | `sl_tlf_cact_fe_zs` |

## Known limits

- **Correlated inputs.** Many indicators move together, so a single coefficient should not be read in isolation, and never as a cause.
- **Neighbours are not independent.** Countries share history and geography, so the true uncertainty is wider than the intervals suggest.
- **Revised data.** Past values are today's revisions. Labels near the line can differ from the World Bank's classification at the time.
- **Who is missing.** Countries without a 2024 income figure or with more than five missing indicators are excluded.
- **Emissions.** Carbon dioxide per person tracks industrial wealth in this data. That is a description, not a recommendation.
