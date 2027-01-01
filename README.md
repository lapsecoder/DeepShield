# DeepShield

A non-commercial image classifier with optional forensic views. Built with React, TypeScript, FastAPI, Pillow and ONNX Runtime CPU. The hosted scanner runs inference on Vercel. The desktop setup runs the same pretrained models locally.

[Open the live scanner](https://deepshield-lapsecoder.vercel.app). Upload a still JPEG, PNG or WebP up to 4 MiB for server-side analysis. The first scan on a new server instance downloads the pinned model weights and can take longer.

## Install and run

From the project folder on Windows, use Python 3.13, Node 24 and PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
npm.cmd ci
npm.cmd run build
curl.exe -fL https://huggingface.co/s-gehring/detectra-openfake/resolve/c84565e5bf8969d95908e12844f551e77ae87105/model.onnx -o s-gehring.onnx
curl.exe -fL https://huggingface.co/Tamarillo/ai-image-forensics-guard-small/resolve/83d030b741f9f4ad8a0e1414498d6b4bbce995ac/onnx/model.onnx -o small.onnx
python app.py
```

Open **http://127.0.0.1:8765** and drop in a still JPEG, PNG or WebP. The app accepts images up to 10 MiB and 25 megapixels. The models run on your CPU. The first installation downloads about 374 MB of model weights. Their checksums are verified before inference.

## Explore a scan

The app combines two pretrained detectors over the whole image. Small compressed JPEGs receive an additional detail pass. Uncertain scores trigger a second scan after JPEG recompression. The results page includes a sensitivity heatmap, frequency spectrum, compression differences and overlapping regional scores. An inconclusive verdict means the detector could not determine the source. A low score cannot verify authenticity.

### Compare forensic views

Choose **Heatmap** or **Compression**, then **Compare with original**. Drag the divider or focus it and use the arrow keys. The original appears on the left. **Full view** restores the diagnostic image. Print and PDF use the full selected view. Frequency uses a separate coordinate system and stays full-screen within the preview.

Under **Model and region scores**, run the region check and select a score to highlight its exact crop. The four overlapping regions show what Detectra examined. A high score alone cannot locate an edit. Moving the divider and switching between loaded crops work entirely in the browser.

### V3 evidence and reports

The reliability panel flags a short side below 224 pixels, heavy JPEG quantization, transparency, model disagreement and conflicts with the optional portrait reference. A JPEG check that changes sides at 50 or moves at least 20 points adds a warning. These are descriptive rules. No flag guarantees correctness. Use **Check regions** to obtain the JPEG comparison if the initial scan skipped it.

The scanner checks embedded Content Credentials with c2pa-python. Remote manifest and online OCSP fetching are disabled. Integrity and signer trust are separate. Declared actions can include generation, AI components, capture and editing. Missing credentials are common. Editable PNG sampler settings and ComfyUI workflow hints are reported separately without returning prompts. Neither metadata nor credentials change the pixel score.

**Print / Save PDF** includes the selected image view, available evidence, model scores, region results if requested, and the original file's SHA-256 fingerprint when browser Web Crypto is available. Review identifying details before sharing. The fingerprint identifies bytes, without proving authorship.

The tab caches the last base result in memory by file digest and portrait setting. Repeating it skips the initial upload and inference. Optional diagnostics may upload again. Clear history or reload to discard the cache. Browser history omits credentials, EXIF and the digest.

See the [v3 checks and limitations](benchmarks/V3.md) for the rejected JPEG experiment and local browser tests.

### Reading a result

The explanation under the verdict describes model agreement, a JPEG recheck or the reason for an inconclusive result. Invalid detector output stops the scan. Opening **Model and region scores** uses the existing result. Select **Check regions** to run the four crops. DeepShield reuses the JPEG score when the first scan already produced one.

### Optional portrait check

For a portrait, select **This is a portrait** before choosing, dropping or pasting an image. The option resets after a successful scan. Under **Model and region scores**, compare the detectors and inspect the experimental prediction set. It can contain one label, both labels or neither. The reference score describes a comparison with real and StyleGAN portraits. It cannot establish authenticity.

The scanner uses the original verdict by default. The portrait check requires explicit selection for each image. Strongly compressed small JPEGs skip calibration, and tiny compressed thumbnails stay inconclusive. API callers can opt in with `POST /api/scan?portrait=true`.

## Evaluation

| Dataset | Binary accuracy at a fixed 0.5 cutoff |
| --- | ---: |
| [Mixed images](benchmarks/mixed.csv), 400 examples | 96.25% |
| [Portraits](benchmarks/portraits.csv), 100 real and 100 StyleGAN faces | 94.0% |
| [Artwork](benchmarks/artwork-v4.csv), previous version, 200 artworks at three sizes | 65.2% |

The portrait test produced 174 correct app verdicts, 8 wrong verdicts and 18 inconclusive results. Binary accuracy counts every image and forces a choice at 0.5. The mixed set is a historical regression benchmark. The artwork benchmark includes repeated views of each artwork. The previous version missed every AI artwork in the 128 px JPEG condition. The app marks strongly compressed thumbnails at that size inconclusive.

These are historical regression results. On a separate [SDXL stress test](benchmarks/SDXL-JPEG35.md) at 256 px and JPEG quality 35, the original detector scored 87.5% and the center-only candidate scored 85%. We retained the original detector.

The [portrait evaluation script](evaluate_faces.py) uses the public test split. To reproduce the two portrait runs in order, install PyArrow and Requests, then run `python evaluate_faces.py` followed by `python evaluate_faces.py --confirm`.

## Verification

For development, run these commands in the activated environment from the repository root. The tests and score replays use local fixtures and saved predictions. Only full image recollection requires model downloads and datasets.

~~~powershell
python -m pip install -r requirements-dev.txt
npm.cmd ci
npm.cmd run build
python -m unittest discover -v
python -m evaluation.evaluate_reliability
python -m evaluation.fit_jpeg
python -m evaluation.report_selfies
python -m evaluation.report_sdxl
~~~

See the [evaluation guide](benchmarks/README.md) for split definitions, calibration assumptions, metrics, collection commands and limitations.

## Local CPU performance

On local machines with at least eight logical processors, the two four-thread ONNX sessions can run concurrently. Smaller hosts and Vercel use the sequential path. Compare the two paths using the same files with `python -m evaluation.scan_speed <folder> --limit 6`. Each source is also tested as a 256 px JPEG at quality 35. The benchmark warms the models, alternates order and checks every response field except elapsed time.

| Local regression subset | Paired inputs | Sequential median | Parallel median |
| --- | ---: | ---: | ---: |
| Generated | 12 | 501 ms | 381 ms |
| Real | 12 | 617 ms | 487 ms |

These are warm local timings from six source files per class in the historical mixed test folder. They exclude network and startup time. All 24 response pairs matched. This check measures performance and output parity only.

## Model credits

The unmodified Detectra OpenFake weights are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), limiting this application to non-commercial use. Guard Small is Apache 2.0. The frontend uses local DM Sans and Instrument Serif fonts and Lucide icons. The experimental classifier is unsuitable for making allegations or high-stakes decisions.
