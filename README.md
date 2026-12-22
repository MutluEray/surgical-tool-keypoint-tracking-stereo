# Surgical tool keypoint tracking in stereo endoscopic video

Finds five keypoints on each of two da Vinci instruments, tracks them over time, lifts them to 3D from two views, and measures the time each stage takes. Everything runs on an Apple Silicon laptop.

This is a skills project. Every stage is an established method; there is no new algorithm here.

![Accuracy per video](figures/fig1_accuracy.png)

## Results (14 test videos, opened once, rules fixed beforehand)

| Claim | Result | Verdict |
|---|---|---|
| Detector usable: PCK@0.1 ≥ 0.80 on dev and on test videos with training tissue | 0.991 dev, 0.732 test | Fail |
| Much worse on new tissue and light (mAP drop ≥ 0.10) | 0.723 to 0.673 | Not shown |
| Kalman filter lowers jitter by ≥ 30 % with ≤ 5 % more error | -65 %, +0.9 % | Pass |
| Kalman beats exponential smoothing | 1.05 px less jitter, same error | Pass |
| Kalman bridges missing detections better than holding the last value | 4.5 px better at 5 frames, 12 px at 15 | Pass |
| Two detections beat one detection + dense matching in 3D | better on 9 of 14 videos | Pass |
| 95th percentile ≤ 33.3 ms per stereo pair | 56.0 ms | Fail |

- Test mAP (OKS 0.50-0.95) 0.692, dev 0.984. Median 3D error 5.7-12.9 mm per video: not enough for guidance.
- After the planned timing run, a cheaper image resize cut the 95th percentile to 23.7 ms (47 pairs per second). Accuracy was rechecked on dev only and did not change.
- Exploratory: part of the test error is a fixed shift of the keypoints on each tool (13.2 px median error, 8.4 px after removing it).

## Data
[SurgPose](https://doi.org/10.5281/zenodo.15278516) (Wu et al., ICRA 2025), CC BY 4.0. Not included here; `prepare_data.py` downloads it one zip at a time (23 GB in total, about 10 GB kept).

## Run
Python 3.11, macOS on Apple Silicon (tested on an M2, 16 GB).

```
python3 -m pip install "ultralytics>=8.4.155" opencv-python scipy requests pyyaml matplotlib psutil
python3 prepare_data.py
python3 train_pose.py --name pose26n_512_full --no-success-stop
python3 predict.py --set dev
python3 evaluate_2d.py --set dev
python3 track.py --set dev
python3 stereo_3d.py --set dev
python3 predict.py --set test
python3 evaluate_2d.py --set test
python3 track.py --set test
python3 stereo_3d.py --set test
python3 profile_pipeline.py
python3 explain_error.py
python3 make_figures.py
python3 make_video.py
```

Settings are tuned with `--set dev`; `--set test` only applies them.

| File | Does |
|---|---|
| `sv1_common.py` | Readers, splits, calibration, triangulation |
| `step0_*.py` | First checks of the data and of training speed |
| `prepare_data.py`, `train_pose.py` | Data and YOLO26n-pose training with early stopping |
| `predict.py`, `evaluate_2d.py` | Detections on every frame; OKS-mAP, PCK, pixel error |
| `track.py`, `stereo_3d.py` | Kalman tracking and dropout test; 3D against labels and robot |
| `profile_pipeline.py` | Time per stage on GPU and CPU (`--resize fast` for the cheaper resize) |
| `explain_error.py` | Exploratory: fixed offset of the labelled spots |

`SV1_lit_check_and_plan.md` holds the plan with its dated changes.

## Limits
Ex vivo tissue; images captured step by step, so no real-time or motion-blur claim; labels come from a second run under UV light; the two arms never swap sides; one training seed; two videos each in test groups B and C. Scores are not comparable with the SurgPose paper, because its OKS constants are not published and the evaluator here is my own.

## Licence
Code: AGPL-3.0 (it builds on Ultralytics, which uses that licence). Data, and the video frames shown here: SurgPose, CC BY 4.0.
