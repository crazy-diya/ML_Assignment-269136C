## Model monitoring report

* Model version **2026.11.02** · fresh ads checked: **150** · time (UTC): 2026-12-21T10:09:13+00:00
* Live accuracy on unseen ads: **MAPE 19.8%** (test MAPE 12.6%, ratio 1.57, alert > 1.3) -> **DEGRADED**
* Median price vs training data: -1.0%
* **Drift detected: YES** (price_lkr, brand, body)

| Feature | Type | PSI | KS p-value | Drift |
|---|---|---|---|---|
| price_lkr | numeric | 0.209 | 0.13869 | YES |
| model_year | numeric | 0.030 | 0.16371 | no |
| engine_cc | numeric | 0.069 | 0.34757 | no |
| mileage_km | numeric | 0.105 | 0.0288 | no |
| brand | categorical | 0.212 |  | YES |
| condition | categorical | 0.091 |  | no |
| fuel_type | categorical | 0.011 |  | no |
| body | categorical | 0.316 |  | YES |
| transmission | categorical | 0.013 |  | no |

_PSI > 0.2 = significant shift. Fresh ads are a stand-in for production traffic._
