# SDXL compression experiment

Run python -m evaluation.report_sdxl to replay paired CPU scores. The feature branch retains the existing scanner. All inputs were center fit to 256 square with Lanczos and encoded once at JPEG 35 with 4:2:0 subsampling. Source images may have prior compression. No neural weights changed.

Development used the 19 remaining SDXL files from the BitMind tiny archive and the first 38 real fit images in the previous collection order. Tried the full and flipped frame, center crop and geometric blends. A center score at 0.20 caught 16 rather than 12 SDXL faces at five binary false positives in development. The candidate multiplies center odds by four and preserves existing abstentions. No settings were selected from fresh results.

Fresh evaluation uses 100 adult face crops sampled from distinct source_image values in 8clabs/sdxl-faces (revision a35b499cd9b49ce30ccf3f6bb5af6dca30515c12) and 100 images from the test folder of cv-talks/selfies (revision 2b1192b6202096fa5af3f6f4b4214852641db67b). Sampling seed 823 per class. Original file and transformed JPEG hashes are unique across the two partitions. Labels follow dataset provenance. Identity overlap and upstream model exposure are unknown. Framing and dataset source differ by class.

For CPU recollection use the existing selfie evaluation caches. Save the pinned labels.json and selfies.tar under work/selfie-check as labels.json and real.tar respectively. Run `python -m evaluation.fetch_sdxl` with an empty SDXL cache and then `python -m evaluation.sdxl_check` to recreate both score files. The extra timing column is an exploratory flip excluded from both policies.

| Fresh measure | Original | Center candidate |
|---|---:|---:|
| Binary correct | 175/200 | 170/200 |
| SDXL detected at 0.5 | 88/100 | 87/100 |
| Real flagged at 0.5 | 13/100 | 17/100 |
| Brier | .0972 | .1111 |
| Ten-bin ECE | .0883 | .0397 |
| App false positive rate | 6% | 6% |
| Decision coverage | 83% | 75.5% |
| Selective accuracy | 92.77% | 93.38% |
| Correct / wrong / inconclusive | 154 / 12 / 34 | 141 / 10 / 49 |

Median shared CPU scan time was 877 ms. Both use the same existing detail pass. The higher selective accuracy involved 15 extra abstentions. Neither achieved over 95%. Treat these data as regression evidence in future iterations.
