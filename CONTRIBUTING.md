# Contributing

Thanks for looking. This is a student-built research prototype; the most useful
contributions right now are evaluation results and failure cases, not features.

## Run the tests

```bash
pip install -r requirements-lite.txt
python tests/run_tests.py     # full suite, no GPU or video needed
python scenarios.py matrix    # 23 documented scenarios
```

## Ground rules

- **Human in the loop, always.** The system flags behaviour for a reviewer; it
  never accuses or acts on its own. Changes that remove innocent explanations
  or reviewer judgement will not be merged.
- **Privacy by design.** No faces, clothing, skin tone or identity features.
  Skeleton geometry and item/bag flags only.
- **Evidence needs corroboration.** A single weak cue (e.g. hand-to-pocket)
  must not alert alone — see the corroboration gate in `rtd/scoring.py` and
  `docs/EVALUATION.md` for why.
- **Honest numbers.** Report false alerts per camera-hour alongside detection
  claims. Synthetic-only validation must be labelled as such.
- **No third-party data or weights.** Dataset files (e.g. RetailAction,
  UCF-Crime clips, SKU-110K) and model checkpoints trained on them stay out
  of the repo; commit code that fetches/indexes them plus source and licence
  notes instead. See `benchmarks/interactions/README.md` and
  `docs/PRODUCTS.md` for the pattern.

## Good first issues

- Run the detector on normal (no-theft) footage and report false alerts/hour.
- Learn a StoreScan profile (`detect.py --storescan-learn`) on normal footage from a real store and report
  how often findings fire there, and whether they were worth a look.
- Exit-without-checkout corroboration using zone sequences.
