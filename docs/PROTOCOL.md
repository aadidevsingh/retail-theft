# Reproducing the CCTV pilot

Use Python 3.12 and a fresh environment. Check the [UCF-Crime terms](https://www.crcv.ucf.edu/research/real-world-anomaly-detection-in-surveillance-videos/) and [Ultralytics licensing](https://www.ultralytics.com/license) before use. The repository contains no CCTV footage or model weights.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt ultralytics==8.4.251 lap==0.5.14 numpy==2.5.5 scipy==1.18.1 opencv-python==5.1.0.95
python benchmark.py --download --out pilot.json
python pilot_report.py pilot.json local-report.html
```

The explicit download option fetches the model from Ultralytics and public videos from the [mteb mirror](https://huggingface.co/datasets/mteb/ucf-crime). Without it, place the model under `data/pilot/yolov8n-pose.pt` and clips under `data/pilot/videos/{normal,theft}` using the filenames in [sources.csv](../benchmarks/ucf/sources.csv). The runner checks SHA-256 hashes before extraction. Use a new work directory for each new extraction. Keep raw video and poses private.

For a cached run, use `python benchmark.py --replay`. Replay checks clip identities, labels, sampling rate and sampled frame counts. It trusts local pose files and cannot verify how they were generated.

## Scoring

The [original temporal annotation file](https://github.com/WaqasSultani/AnomalyDetectionCVPR2018/blob/master/Temporal_Anomaly_Annotation.txt) by Sultani, Chen and Shah supplies frame ranges. Divide each nonnegative pair by 30 fps to obtain [events.csv](../benchmarks/ucf/events.csv). No person IDs are supplied. A different person's alert can coincide with an event.

We ran full clips through YOLOv8n-pose and ByteTrack on CPU at 10 fps and image size 416 with minimum track length 1. The rules used a 30-second cooldown with no zones, StoreScan, object weights or trained behaviour classifier. This isolates the pose baseline. Hardware and library changes can affect tracks.

Each primary alert can match one event and each event can claim one alert. The solver maximizes matches, then minimizes summed absolute time from onset. The default adds three seconds on either side. A second calculation allows no padding. Updates and escalations stay with the original review and do not generate additional matches. Unmatched alerts include duplicates. The JSON field `false_alerts` means unmatched, which may include unlabelled activity. Matched indices are zero-based event and alert positions within a clip.

Use `evaluate.py --strict` for new benchmarks. Older pose archives lack full sampled duration and must be regenerated in a fresh directory. Measured duration is sampled frames divided by effective fps, rounded up to the sampling interval. Missing metrics are exported as JSON null.
