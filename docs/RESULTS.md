# Results

All numbers below come from files in `data/catalog/` and were produced by the scripts in `scripts/`.
Everything is a **single run with seed 42** unless stated; differences of about 0.02 IoU or less are
inside run-to-run noise and should not be read as a ranking.

## 1. Flood segmentation on held-out countries (Sen1Floods11, hand labels)

Protocol: train on USA, Paraguay, Mekong, Pakistan, Somalia, Nigeria, Spain; validate on Ghana; test on
India, Sri-Lanka, Bolivia (125 chips, 27.7 M labelled pixels). No chip of a test event is seen in training.
Metric: pooled IoU of the water class (all water, permanent water included, as the labels are).

| Method | Inputs | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| Global VV threshold (-16.5 dB) | S1 | 0.359 | 0.917 | 0.371 |
| Otsu per chip, VV | S1 | 0.453 | 0.647 | 0.603 |
| Global VH threshold (-23.4 dB) | S1 | 0.550 | 0.899 | 0.587 |
| Random forest | S1 | 0.556 | 0.668 | 0.768 |
| U-Net (ResNet18) | S1 | 0.597 | 0.722 | 0.775 |
| MNDWI > 0 | S2 | 0.525 | 0.538 | 0.957 |
| NDWI > 0 | S2 | 0.717 | 0.915 | 0.768 |
| Random forest | S2 | 0.714 | 0.736 | 0.959 |
| U-Net | S2 | 0.754 | 0.846 | 0.874 |
| Prithvi-EO-2.0 tiny (6 M) | S2 | 0.715 | - | - |
| Prithvi-EO-2.0 100M | S2 | 0.727 | 0.849 | 0.835 |
| Random forest | S1+S2 | 0.757 | 0.781 | 0.962 |
| U-Net early fusion | S1+S2 | 0.727 | - | - |
| U-Net late fusion | S1+S2 | **0.762** | 0.899 | 0.833 |

Reading it:
* Optical water indices and S2 models do well when S2 exists. S1-only is the weakest input (0.60 for
  the best S1 model), which matters because monsoon scenes often have no usable optical image.
* A random forest on S1+S2 (0.757) is within noise of the best deep model (0.762). The deep model's
  advantage is not demonstrated here.
* **Missing optical data hurts fusion models badly:** the late-fusion U-Net scores 0.453 when S2 is hidden
  at test time, below the S1-only U-Net (0.597). Modality dropout in training (p = 0.3) did not prevent it.
* Prithvi-EO-2.0 did not beat a plain U-Net in this setup (4 GB GPU, batch 2 with gradient accumulation
  for the 100M model, fp32). The 300M variant does not fit in 4 GB (6.1 GB measured) and was not trained.

## 2. Label efficiency (IoU on the same test countries)

| Model | 10% of labels | 25% | 100% |
| --- | --- | --- | --- |
| U-Net, S1 | 0.533 | 0.570 | 0.597 |
| U-Net, S2 | 0.602 | 0.693 | 0.754 |
| U-Net, early fusion | 0.626 | 0.642 | 0.727 |
| Prithvi tiny | 0.526 | 0.626 | 0.715 |
| Prithvi 100M | 0.505 | 0.589 | 0.727 |

Prithvi did not show better label efficiency than the U-Nets here; at 10% of the labels it was the
lowest. Fractions are nested, seeded subsets of the training chips (10% is contained in 25%).

## 3. Label noise (S1 U-Net, 100% of chips)

| Training labels | IoU |
| --- | --- |
| Hand labels | 0.597 |
| Weak labels (S1 Otsu) | 0.547 |
| Hand + weak | 0.583 |

Validation and test always use hand labels.

## 4. Domain shift

Each held-out country scored on the chips that are not used as shots (5 labelled chips per country).

| Model | Country | As trained | Test-time normalisation | 5-shot fine-tune |
| --- | --- | --- | --- | --- |
| U-Net S1 | India | 0.536 | 0.491 | 0.544 |
| U-Net S1 | Sri-Lanka | 0.712 | 0.641 | 0.678 |
| U-Net S1 | Bolivia | 0.673 | 0.669 | 0.696 |
| U-Net late | India | 0.728 | 0.692 | 0.680 |
| U-Net late | Sri-Lanka | 0.844 | 0.821 | 0.836 |
| U-Net late | Bolivia | 0.769 | 0.611 | 0.767 |

Neither adaptation helped reliably; test-time normalisation made things worse in all six cases. With 10-63
evaluation chips per country these numbers are noisy.

Input gap to our events (`data/catalog/domain_gap.json`): the Sen1Floods11 S1 chips are GRD in dB; our
scenes are Planetary Computer RTC. Median VV is -9.2 to -12.0 dB in the training countries and -6.9 to
-8.7 dB in our Godavari and Assam scenes (about 1-3 dB brighter). No labels exist for the two events, so the
trained models are **not validated there**; the event maps in section 6 use the thresholding method.

## 5. Model compression and latency (late-fusion U-Net, CPU, 512 px chip, 125 test chips)

| Format | Size | CPU latency per chip | IoU |
| --- | --- | --- | --- |
| ONNX fp32 | 114.7 MB | 225.8 ms | 0.7616 |
| ONNX dynamic INT8 | 28.9 MB | 456.1 ms | 0.7622 |

INT8 is four times smaller with the same IoU, but about twice as slow on this CPU. It is a size saving here,
not a speed saving.

## 6. Event maps (SAR thresholding, same-orbit pairs)

Godavari, pre 2022-07-02 vs flood 2022-07-14 (orbit 92 descending). Flooded area counts only observed pixels.

| District | Observed | Flooded (ha) | Flooded cropland (ha) |
| --- | --- | --- | --- |
| Bhadradri | 99.5% | 79,009 | 44,081 |
| West Godavari | 65.4% | 65,047 | 38,281 |
| Jayashankar | 99.99% | 23,092 | 14,726 |
| Mulugu | 100% | 17,429 | 9,339 |
| East Godavari | 4.9% | 1,899 | 50 |

East Godavari and West Godavari are **partially observed** by this pair (cutoff 80%, `config/gee.yaml`);
their totals are for the observed part only and must not be read as low flooding.

### Agreement between the Earth Engine and local pipelines (not accuracy)

Earth Engine (GRD, focal-median speckle filter, global Otsu -12.70 dB, median mosaic over mixed orbits)
against the local pipeline (RTC, same-orbit pair, Otsu -11.11 dB), on the 100 m grid and only where both
have valid pixels: IoU 0.409; flooded area on that footprint 165,275 ha (local) vs 99,008 ha (EE). Per
district IoU: Bhadradri 0.544, Mulugu 0.395, Jayashankar 0.395, West Godavari 0.263, East Godavari 0.089.
The agreement IoU of 0.409 is low. The causes of the area gap were **not tested**; they were not isolated by experiment (threshold, filter, GRD vs RTC, orbit mixing and
the slope mask are all candidates). Neither map is ground truth.

Assam (Earth Engine run 2026-12-23, six districts, all 100 % observed, same Otsu method, threshold -12.70 dB): agreement
IoU **0.482** over 1,181,131 common 100 m pixels (`data/catalog/assam_2022_gee_vs_local.json`); flooded area on that
footprint 201,026 ha (local) vs 194,910 ha (EE), so the areas agree within 3 % while the pixels overlap by less than half.
Per district IoU: Nalbari 0.552, Barpeta 0.505, Kamrup 0.496, Darrang 0.527, Morigaon 0.416, Nagaon 0.330. Earth Engine's own
server-side area (10 m, `reduceRegions`) is 143,905 ha in total and differs from the 100 m download by 1.09x to 2.05x per
district (Godavari: within about 13 %), so an EE area is only meaningful together with the scale it was evaluated at. The cause
was **not tested**. The Assam comparison script also needed a one-pixel edge guard (grid origin and pixel size checked first).

## 7. Sanity check against reported figures

Only figures from documents that were downloaded and read are used for ratios (`data/catalog/reported_figures.json`,
retrieved 2026-12-23). They are **state-wide** totals of crop area *affected* on a given day. No district-wise table
could be opened for either event, so **no district rank comparison was run**. ASDMA daily reports and the NRSC Godavari
report did not open (links returned a "Page not found" page or a 196-byte response). A "67,864 ha, eight districts"
table found by search was rejected: it describes October 2020, not July 2022.

| Event | Reported (opened source) | Our estimate | Ratio |
| --- | --- | --- | --- |
| Assam, June 2022 | 107,370.43 ha crop area affected, 33 districts, 20 June (Sphere India sitrep quoting Assam SDMA) | 184,491 ha flooded cropland in **six** districts, 16 June scene | 1.72x the whole-state report |
| Godavari, Andhra Pradesh, July 2022 | 11,280.47 ha crop area affected, cumulative to 18 July (Sphere India sitrep, source MHA) | 38,331 ha in East + West Godavari, 14 July scene; both districts partly observed (East 4.9 %, West 65 %) | 3.40x |
| Godavari, Bhadradri (Telangana) | about 4,380 ha in a news report, **from a search summary, primary source not opened** | 44,081 ha | not used for a conclusion |

`data/catalog/reported_comparison.json` holds the first two rows. In both opened cases our estimate for a subset of the
state exceeds the whole-state report. Reports count damage assessed by officials; we count cropland pixels under water on
one acquisition. Candidate causes, all **not tested**: WorldCover "cropland" includes rice paddy that is wet in the
monsoon, the Assam pre-flood scene (4 June) may already be partly wet, one scene-wide Otsu threshold, the JRC
permanent-water mask leaving seasonal water, report lag (the reports are from 1 to 5 days after our scenes), and
district boundaries that changed in Andhra Pradesh in April 2022. The numbers are **unvalidated SAR-derived estimates,
which can over- or under-count**, not damage estimates. What would settle it: ASDMA district tables for 14-20 June
2022 and Andhra Pradesh / Telangana agriculture-department district enumeration, then a rank correlation.

## 8. Error gallery

`docs/assets/error_gallery_unet_late_hand_100.png` shows the six worst test chips (late-fusion U-Net, chips with
at least 2,000 water pixels). Read from the image, not from a labelled error taxonomy:
* Thin rivers a few pixels wide are missed (Sri-Lanka_49764, India_624341): the largest error is false negatives.
* In steep terrain with layover and radar shadow (India_273873) the model marks a shadowed corner as water and
  misses the real river.
* Coastal chip (India_118868): the model labels the sea, which lies outside the labelled area.
* Chips with many small ponds (India_79637) are partly recovered.

## 9. Calibration and uncertainty (late-fusion U-Net, 125 held-out test chips)

`scripts/uncertainty.py`, one deterministic forward pass, `data/catalog/uncertainty_unet_late_hand_100.json`,
figure `docs/assets/uncertainty_unet_late_hand_100.png` (the three highest-entropy chips). Over 27,740,110 valid pixels: ECE 0.0108,
Brier 0.0257, pixel error rate 3.27 %. Mean predictive entropy is 0.079 bit on correct pixels and 0.560 bit on wrong
ones, so the entropy map points at the places where the model errs. ECE is dominated by the easy background and says
little about the flood boundary. No ensemble or test-time augmentation was used, and uncertainty was not computed on the
event scenes.

## 10. Input drift monitor

`scripts/monitor_scenes.py` compares the VV percentiles of the four event scenes with the mean of the Sen1Floods11
per-country values (`data/catalog/monitoring_report.json`). With the default, untuned thresholds (median shift above 3 dB or
spread change above 50 %) one scene is flagged: Godavari 2 July 2022 (`spread_change`). The median of every event scene is
1 to 3 dB brighter than training. A flag means "review"; it was not validated against known failures.
