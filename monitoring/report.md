## Model monitoring report

* Model version **2026.11.02** · fresh ads checked: **150** · time (UTC): 2026-12-14T18:33:08+00:00
* Live accuracy on unseen ads: **MAPE 20.6%** (test MAPE 12.6%, ratio 1.63, alert > 1.3) -> **DEGRADED**
* Median price vs training data: -3.9%
* **Drift detected: YES**

| Feature | Type | PSI | KS p-value | Drift |
|---|---|---|---|---|
| price_lkr | numeric | 0.080 | 0.20594 | no |
| model_year | numeric | 0.026 | 0.67137 | no |
| engine_cc | numeric | 0.119 | 0.86359 | no |
| mileage_km | numeric | 0.032 | 0.33731 | no |
| brand | categorical | 0.100 |  | no |
| condition | categorical | 0.075 |  | no |
| fuel_type | categorical | 0.001 |  | no |
| body | categorical | 0.052 |  | no |
| transmission | categorical | 0.006 |  | no |

_PSI > 0.2 = significant shift. Fresh ads are a stand-in for production traffic._
