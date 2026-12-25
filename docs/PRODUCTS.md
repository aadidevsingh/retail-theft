# Can shelf detections explain a shopper alert?

**Decision — keep product observations in offline review.** The shelf detector produced boxes in a CCTV aisle, but the tracker found no complete shelf departure. The model has learned to localize some packaged goods. We have no demonstrated improvement in theft detection.

[Hand-region experiment](HAND_REGIONS.md) · Optional `--shelf-hand-regions` increased wrist proximity on clip 028. The frozen aisle produced 24 candidate contacts versus 19 in the live sequence. Both produced zero departures. Keep full-frame inference as the default.

## Three different measurements

| Question | Sample | Result |
|---|---|---|
| Can the model locate products? | 100 held-out SKU-110K images, 14,439 boxes | 36.5% mAP50, 14.5% mAP50–95 |
| Can the pipeline follow a product away from the shelf? | One 320 × 240 aisle clip, Shoplifting028 | 2,076 proposals across 307 frames with tracked people. Zero shelf departures and zero waist observations |
| Did earlier rule checks help on new CCTV? | Six additional UCF-Crime clips, three labelled events | Both timings matched two events, missed one and produced four unmatched alerts |

### Shelf model

I fine-tuned YOLOv8n with a single product class for five CPU epochs at 416 pixels, freezing the first ten layers. Training used 100 images with 14,511 boxes. Validation used 25 images with 3,469 boxes. The first 100 test images were reserved for the final evaluation. The model reached 48.6% precision and 41.9% recall at the evaluator's selected operating point. These refer to bounding boxes on shelf photographs. The live observer uses a fixed 0.25 confidence cutoff.

[Training history](../benchmarks/products/results.csv) · [Test metrics](../benchmarks/products/test.json) · [Split counts](../benchmarks/products/counts.json)

### CCTV and review burden

The six clips were separate from the original 12-clip pilot but came from the same dataset. At threshold 0.75, both the original and first eligible checks generated six primary alerts. Alerts at 21.4 seconds in 028 and 37.7 seconds in 049 fell within their respective labels. The only alert in 037 came at 7.2 seconds, well before its 38–40 second label. One alert occurred on normal clip 019. Total sampled footage was 313.4 seconds, including only 150.2 seconds of normal video. Timing labels cannot verify identity. Avoid extrapolating hourly rates from this sample.

[Clip list and checksums](../benchmarks/products/sources.csv) · [Original timing](../benchmarks/products/baseline.json) · [Earlier checks](../benchmarks/products/early.json)

For 028, I marked the two visible shelf faces using a frame from this clip, then ran the live observer alongside the pose rules. The two pose alerts are independent of the shelf model. Repeated proposals for the same box count each frame. The clip has no annotated product trajectories, so the zero departures cannot establish pickup accuracy.

### How to interpret product evidence

1. A separate shelf map uses image-space polygons over merchandise. Floor zones continue to use the person's feet.
2. A one-to-one assignment links nearby boxes of similar size. Each wrist can support only one nearby box. Ambiguous hands, stale tracks and low-confidence joints break the association.
3. A candidate must appear at the same wrist on the shelf in at least two samples. The object and wrist must move together away from the shelf. A later, sustained observation near the hips gets a separate timestamp under the same product ID.
4. With the optional general-purpose object detector enabled, overlapping personal-object boxes such as phones and bags veto a proposal. A store selling phones would lose valid candidates. The system cannot determine ownership. An item first seen away from a shelf has no evidence of shelf origin.
5. Product observations are recorded locally. Same-track observations from the preceding eight seconds appear on the existing review card. They cannot generate an alert, increase its score or trigger intervention. The waist observation describes proximity only.

### Reproduce

Use Python 3.12 and the [pilot environment](PROTOCOL.md). The pilot checkpoint (shelf-pilot.pt) is not in this repository: it was trained on non-commercial SKU-110K data (see Training and rights below), so train your own with train_products.py, or use a separately supplied copy verified against the SHA-256 below, placed in the project root. Download the external clips only after checking the source terms.

```bash
python benchmark.py --external --download --out external.json
python benchmark.py --external --replay --early-check --out external-early.json
python detect.py --source data/pilot/external/videos/theft/Shoplifting028_x264.mp4 --weights data/pilot/external/yolov8n-pose.pt --mode rules --fps 10 --imgsz 416 --early-check --shelf-weights shelf-pilot.pt --shelves benchmarks/products/shelves028.json --privacy skeleton --alerts-dir alerts/028
python make_report.py --alerts-dir alerts/028
```

The session summary is written to products-SESSION.json even for zero observations. When present, products.jsonl contains event timestamps and temporary IDs. Use a fresh directory per run. For local experiments edit shelves.example.json to fit the camera. Adding --held-items enables the COCO personal-object veto and also changes the existing hand evidence rules. It was off in the 028 observer check.

### Training and rights

Source images come from Goldman et al., *Precise Detection in Densely Packed Scenes*, CVPR 2019, via [FineSKU110k](https://huggingface.co/datasets/finedet/sku110k/tree/7ea75d4356712a28d86d8000598d68467ebb1b9b/data). The mirror identifies the data as [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/). This is a non-commercial research prototype. Review [Ultralytics licensing](https://www.ultralytics.com/license) separately before distributing or deploying. The repository's MIT licence does not cover these external inputs or the supplied checkpoint.

Use the first parquet shard from each split at the linked revision, renamed train.parquet, validation.parquet and test.parquet in data/sku. The script reads the first row group, converts COCO boxes to normalized YOLO labels, checks for duplicate image bytes and creates the three splits. The pilot used the first row groups only. Use a fresh output directory.

```bash
python -m pip install pyarrow==27.0.0
python train_products.py data/sku data/product-run --weights yolov8n.pt
```

The selected checkpoint is in data/product-run/shelf/weights/best.pt. Only load trusted weights. Supplied checkpoint SHA-256 is c22ffc64d21fdcf75f1291fb055b6caf84f65e47e7edbdfdd46dd794258f1844.

### Next experiment

Collect permissioned, paired examples of pickups, returns to a shelf, and personal belongings at the intended camera angle. Label the product ID, hand, contact and release times, visibility and final disposition. Measure verified pickup recall, wrong-person associations, and extra review time on separate camera days before allowing product evidence to influence alert priority.

### Audit a shelf run

Add `--shelf-trace` to the detect.py command above. This creates one local
`shelf-trace-SESSION.jsonl` file per run. Use a fresh alerts directory so the
wildcard below selects one file.

```bash
python shelf_audit.py alerts/028/shelf-trace-*.jsonl
python shelf_audit.py alerts/028/shelf-trace-*.jsonl --start 19 --end 28
```

The second command includes both endpoints in video seconds. Each row in the
trace represents a sampled frame, including frames without a tracked person.
Only frames with a person run the product model. Each valid box gets one
outcome. An invalid box counts separately. A shelf contact is a temporary
association with one wrist, not evidence of a verified pickup.

Read the outcomes in the order the tracker checks them.

1. Already completed tracks and personal-item vetoes take precedence. A usable
   wrist needs a confident torso, at least 12 pixels of torso length, and
   wrist confidence of at least 0.5.
2. `too_far` means no usable wrist was within 0.38 torso lengths of the box
   centre. `oversize` means nearby wrists existed but the box failed the
   size check for all of them. The tracker then checks multiple hands, time
   gaps, ties and competing boxes.
3. A new wrist association starts on or off the shelf. Only an on-shelf
   start can progress to a departure. A repeated on-shelf sample is
   required. Departure requires leaving all mapped shelves, at least
   0.2 seconds of contact, sufficient travel and consistent wrist movement.
4. Post-departure observations distinguish waiting near the waist, being
   away, returning or timing out, and a sustained waist observation.

The first failed check can mask later checks. Counts describe box updates.
Track IDs can fragment or switch. Expiry counts are separate from box outcomes.
For a selected interval, contact interruption counts cover only contacts
started inside it. A pending contact may continue beyond the interval.
The trace contains local product track numbers and times. Keep it private
and share only aggregates. It contains no pixels, joint coordinates or
person identifiers. Delete local traces after analysis.
