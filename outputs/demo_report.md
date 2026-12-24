# Demo results (synthetic data)

| Model | CV MAE (USD) | CV MAPE | CV R² | Holdout MAE | Holdout MAPE | Holdout R² |
|---|---|---|---|---|---|---|
| Ridge baseline (log price) | 22,256 ± 621 | 8.85% ± 0.27 | 0.9578 | 22,209 | 8.69% | 0.9598 |
| Gradient boosting (log price/m²) | 21,615 ± 859 | 8.47% ± 0.26 | 0.9612 | 22,292 | 8.60% | 0.9588 |

Prediction interval (nominal 80%): raw quantile coverage 69.8% (mean width 24.3%), after conformal calibration 78.2% (mean width 28.9% of price), holdout n=800.

## Demo valuations

| Property | Estimate | Interval | Comps value | Top driver |
|---|---|---|---|---|
| A_riverside_townhouse | 307,131 | 262,847 – 336,994 | 317,510 | location (-31,885) |
| B_old_harbor_apartment | 247,344 | 184,224 – 263,180 | 201,917 | size_m2 (-136,687) |
| C_bayview_detached | 723,803 | 590,562 – 879,754 | 614,750 | size_m2 (+309,565) |
| D_ironworks_fixer_upper | 116,657 | 99,236 – 148,298 | 134,007 | neighborhood (-62,770) |

## Permutation importance (MAE increase, USD)

- size_m2: 90,698 ± 555
- neighborhood: 53,007 ± 1,377
- condition: 19,632 ± 769
- year_built: 11,374 ± 76
- lot_size_m2: 8,507 ± 154
- lat: 5,996 ± 392
- lon: 4,189 ± 380
- property_type: 2,420 ± 224
- bathrooms: 1,853 ± 136
- garage: 759 ± 77
- bedrooms: 443 ± 160

Validation example: size_m2=-5 -> HTTP 422 (Input should be greater than 15)
