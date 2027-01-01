# Example evaluation

## Headline

| Metric | Value |
| --- | --- |
| Clips | 3 |
| Footage duration (s) | 360.0 |
| Camera-hours | 0.1000 |
| Alerts (raw) | 4 |
| Alerts (counted) | 3 |
| Alerts per camera-hour | 30.00 |
| True positives (TP) | 1 |
| False positives (FP) | 1 |
| False negatives (FN) | 1 |
| Precision | 0.500 |
| Recall | 0.500 |
| F1 | 0.500 |
| Match tolerance (s) | 3.0 |

## Alerts by label

| Label | Clips | Duration (s) | Alerts | Alerts per camera-hour |
| --- | ---: | ---: | ---: | ---: |
| normal | 1 | 120.0 | 0 | 0.00 |
| theft | 2 | 240.0 | 3 | 45.00 |

## Per-clip scores

| Clip | TP | FP | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 1 | 1 | 0 | 0.500 | 1.000 | 0.667 |
| b | 0 | 0 | 1 | n/a | 0.000 | n/a |

## Notes

- Development clips only; not held-out evidence.

n/a means undefined for this run (for example no alerts, no labelled windows, or unknown durations), not zero.
