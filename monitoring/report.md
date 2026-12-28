## Model monitoring report

* Model version **2026.11.02** · fresh ads checked: **150** · time (UTC): 2026-12-28T10:56:19+00:00
* Live accuracy on unseen ads: **MAPE 17.2%** (test MAPE 12.6%, ratio 1.36, alert > 1.3) -> **DEGRADED**
* Median price vs training data: +10.3%
* **Drift detected: YES**

| Feature | Type | PSI | KS p-value | Drift |
|---|---|---|---|---|
| price_lkr | numeric | 0.081 | 0.04379 | no |
| model_year | numeric | 0.061 | 0.83435 | no |
| engine_cc | numeric | 0.175 | 0.1266 | no |
| mileage_km | numeric | 0.177 | 0.27201 | no |
| brand | categorical | 0.097 |  | no |
| condition | categorical | 0.087 |  | no |
| fuel_type | categorical | 0.086 |  | no |
| body | categorical | 0.044 |  | no |
| transmission | categorical | 0.094 |  | no |

_PSI > 0.2 = significant shift. Fresh ads are a stand-in for production traffic._
