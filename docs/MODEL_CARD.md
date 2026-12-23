# Model card: late-fusion U-Net for flood water (`unet_late_hand_100`)

**Task.** Binary water segmentation on 256x256 chips from Sentinel-1 (VV, VH) and six Sentinel-2 bands (B2, B3, B4, B8A, B11, B12),
two encoders fused late (8 input channels). Flood vs permanent water is separated afterwards with a JRC occurrence mask, not by the model.

**Training data.** Sen1Floods11 hand-labelled chips (446 in total). Own country-held-out split (seed 42): train USA, Paraguay,
Mekong, Pakistan, Somalia, Nigeria, Spain (268 chips); validation Ghana; test India, Sri-Lanka, Bolivia (125 chips).
Hand labels only; weak labels were tested separately and scored lower. 40 epochs, fp32 (fp16 gave NaN output on the
training GPU), peak VRAM 1,775 MB.

**Test IoU, held-out countries** (`data/catalog/results_models_heldout.json`): all 0.762; Bolivia 0.771; India 0.716;
Sri-Lanka 0.833. With Sentinel-2 hidden at inference: 0.453. Calibration on the same chips
(`data/catalog/uncertainty_unet_late_hand_100.json`): ECE 0.011, Brier 0.026, mean entropy 0.079 bit on correct pixels vs
0.560 bit on wrong ones. ECE is dominated by the easy background; it says little about the flood boundary.

**Export.** ONNX fp32 114.7 MB, 225.8 ms per chip on CPU, IoU 0.7616; dynamic INT8 28.9 MB, 456.1 ms, IoU 0.7622
(`data/catalog/export_unet_late_hand_100.json`).

**Known failure modes** (from the error gallery, read from the image, not a labelled taxonomy): thin rivers a few pixels wide
are missed; radar shadow and layover in steep terrain produce false water; coastal sea outside the labelled area; many small
ponds only partly recovered. Needs Sentinel-2: without it IoU drops to 0.453, and in monsoon cloud S2 is often unusable.

**Domain shift.** Event scenes (Godavari, Assam) are 1-3 dB brighter in VV at the median than the training chips
(`data/catalog/domain_gap.json`). Test-time normalisation lowered IoU in all six tested cases; five-shot fine-tuning gave mixed
results (`domain_shift_*.json`). The impact tables for the two events use the Otsu baseline; the network is evaluated on the
Sen1Floods11 held-out countries above.

**Intended use.** Research and portfolio demonstration of flood mapping; event areas in `docs/RESULTS.md` are SAR-derived
estimates of cropland under water. Operational flood response or insurance use would need local reference data first.

**Scope.** Metrics are reported per country (Bolivia, India, Sri-Lanka), not per land-cover class. The registry is the local
MLflow store; promotion between stages is manual. Training data covers Sen1Floods11 events from 2016-2019.
