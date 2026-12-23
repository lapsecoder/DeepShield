# DeepShield

A non-commercial image classifier with optional forensic views. Built with React, TypeScript, FastAPI, Pillow and ONNX Runtime CPU. The hosted scanner runs inference on Vercel. The desktop setup runs the same pretrained models locally.

[Open the live scanner](https://deepshield-portfolio-demo.vercel.app). Upload a still JPEG, PNG or WebP up to 4 MiB for server-side analysis. The first scan on a new server instance downloads the pinned model weights and can take longer.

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

## Evaluation

| Dataset | Binary accuracy at a fixed 0.5 cutoff |
| --- | ---: |
| [Mixed images](benchmarks/mixed.csv), 400 examples | 96.25% |
| [Portraits](benchmarks/portraits.csv), 100 real and 100 StyleGAN faces | 94.0% |
| [Artwork](benchmarks/artwork-v4.csv), previous version, 200 artworks at three sizes | 65.2% |

The portrait test produced 174 correct app verdicts, 8 wrong verdicts and 18 inconclusive results. Binary accuracy counts every image and forces a choice at 0.5. The mixed set is a historical regression benchmark. The artwork benchmark includes repeated views of each artwork. The previous version missed every AI artwork in the 128 px JPEG condition. The app marks strongly compressed thumbnails at that size inconclusive.

The [portrait evaluation script](evaluate_faces.py) uses the public test split. To reproduce the two portrait runs in order, install PyArrow and Requests, then run `python evaluate_faces.py` followed by `python evaluate_faces.py --confirm`.

## Verification

After installing dependencies and building the frontend, install HTTPX for the API tests and run `python -m unittest test_app`.

## Model credits

The unmodified Detectra OpenFake weights are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), limiting this application to non-commercial use. Guard Small is Apache 2.0. The frontend uses local DM Sans and Instrument Serif fonts and Lucide icons. The experimental classifier is unsuitable for making allegations or high-stakes decisions.
