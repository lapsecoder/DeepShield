# Reproducing the reliability review

Run the [verification commands](../README.md#verification) from the repository root with Python 3.13. The offline scripts read the checked-in CSVs, verify the stored calibration coefficients within 0.000001 and print metrics. Leave DEEPSHIELD_RELIABILITY unset during replay. Timings vary by machine. The checked-in reports record the original CPU runs.

## What the scanner uses

The default scanner preserves the raw verdict. General scans show model disagreement. Portrait calibration requires an explicit opt-in per upload. The portrait comparison uses a logistic mapping from the final raw score and a split conformal prediction set. A point gap compares the initial routed Detectra and Guard Small outputs before any JPEG recheck.

For local experiments, set DEEPSHIELD_RELIABILITY before starting Python. The value off disables the added diagnostics. The value conformal permits a portrait verdict only when the reference set contains that single label and the existing verdict agrees. The value jpeg-experiment exposes a rejected experimental mapping for eligible portrait JPEGs. Tiny compressed thumbnails stay inconclusive in every mode.

## Data and interpretation

The [paired scores](reliability.csv) group versions by original file hash. After historical exclusions, sorted SHA-256 hashes assign 200 portraits to fitting, 100 to conformal calibration and 100 to testing. JPEG quality 55 versions of test portraits stay in the test partition. The separate artwork evaluation uses 60 images. The original run checked for duplicate decoded pixels across 460 originals. The face splits share a source and a generator. Identity overlap, related scenes and pretraining exposure remain unknown.

The [comparison](reliability-report.txt) fits logistic regression with C=1 and exploratory isotonic regression on 200 raw scores. For each label, split conformal includes it when its absolute error is at most the 91st smallest of the 100 calibration errors. Under exchangeability of calibration and future labeled examples for a fixed scorer, this targets at least 90% marginal inclusion over the random calibration sample and future example. It gives no guarantee for one image, one subgroup, accepted verdicts or shifted inputs. The set can contain zero, one or two labels.

| Input | Raw Brier | Logistic Brier | Logistic set inclusion |
| --- | ---: | ---: | ---: |
| Portraits | 0.0986 | 0.0917 | 88% |
| Same portraits, JPEG 55 | 0.2503 | 0.2803 | 54% |
| Artwork | 0.1729 | 0.1713 | 73.3% |

Brier is mean squared error. Expected calibration error uses ten equal-width bins weighted by count. Both include abstentions. False-positive rate divides incorrect AI verdicts by all human inputs. Decision coverage counts the share receiving a verdict. Selective accuracy counts correct answers among those verdicts. Set inclusion measures whether the set contains the dataset label. In the offline comparison, calibration-only policies require agreement with the recalibrated verdict, while set policies require a matching singleton. Isotonic sets reduced wrong portrait calls from seven to four but also reduced correct calls from 81 to 78. The raw classifier remains the default.

The mixed and portrait archives are historical regressions. The generator rows replay stored Synthbuster Plus scores and contain only 11–12 generated examples per generator. No generator-specific false-positive rate can be estimated without negatives. See the [selfie tests](SELFIE-RELIABILITY.md) and [SDXL review](SDXL-JPEG35.md) for separate evaluation protocols and failure cases.

## Optional image recollection

These commands overwrite local score CSVs. Use a disposable checkout with both ONNX files. Run python evaluate_faces.py to cache the pinned real/StyleGAN test shards and create the original exclusion list. Put both train parquet shards from [OmAlve/Real-VS-AI-Art](https://huggingface.co/datasets/OmAlve/Real-VS-AI-Art/tree/b02bcaecc3e94c6a1e76fc14e06be4e61d84427f/data) in work/art-specialist. Run python -m evaluation.collect_reliability. For the separate JPEG and SDXL datasets follow the two linked protocols in order. Historical generator rows are supplied as saved predictions for replay only.
