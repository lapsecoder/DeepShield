import os
from evidence import credentials, limitations, workflow_hint
import base64, io, threading, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageChops, ImageEnhance
from fastapi import FastAPI, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
import tiles

ROOT = Path(__file__).parent
LIMIT = (4 if os.environ.get('VERCEL') else 10) * 1024**2
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1','localhost','testserver', *([os.environ.get('VERCEL_URL',''),os.environ.get('VERCEL_PROJECT_PRODUCTION_URL',''),'deepshield-portfolio-demo.vercel.app','deepshield-lapsecoder.vercel.app'] if os.environ.get('VERCEL') else [])])
lock = threading.Lock()
from scorer import verdict, rgb
from reliability import annotate, compressed_portrait_input, explain_verdict
from routing import assess, use_detail, compare_jpeg
from forensic import InvalidModelOutput, detectra_margin as margin, detectra_tensor, load, sigmoid

def diagnostics(im, *, include_jpeg=True):
    boxes = tiles.boxes(*im.size)
    regions = [float(sigmoid(margin(detectra_tensor(im.crop(box))))) for box in boxes]
    result = {"regions": regions, "regionBoxes": boxes}
    if include_jpeg:
        result["check"] = compare_jpeg(im)
    return result

def encode(im):
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()

def spectrum_image(small):
    gray = np.asarray(small.convert('L'), dtype=float)
    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray-gray.mean()))))
    low, high = np.percentile(spectrum,[5,99.8])
    if high <= low:
        high = spectrum.max()
    return Image.fromarray(np.clip((spectrum-low)*255/max(1,high-low),0,255).astype('uint8'))

def maps(im, x, heat=False):
    # The map renderers only read the input. Avoid copying the full raster.
    scale = min(1, 640 / max(im.size))
    small = im if scale == 1 else im.resize(
        tuple(max(1, round(n * scale)) for n in im.size),
        Image.Resampling.BICUBIC, reducing_gap=2.0,
    )
    if not heat:
        buf = io.BytesIO()
        small.save(buf, 'JPEG', quality=90)
        diff = ImageChops.difference(small, Image.open(buf).convert('RGB'))
        return dict(Frequency=encode(spectrum_image(small)), Compression=encode(ImageEnhance.Brightness(diff).enhance(12)))
    baseline = margin(x)
    changes = np.zeros((5,5))
    edges = np.linspace(0,x.shape[0],6,dtype=int)
    for i,j in np.ndindex(changes.shape):
        masked = x.copy()
        masked[edges[i]:edges[i+1],edges[j]:edges[j+1]] = 0
        changes[i,j] = abs(baseline-margin(masked))
    mask = Image.fromarray((changes*255/max(.01,changes.max())).astype('uint8')).resize(small.size,Image.Resampling.BILINEAR)
    colors = ImageOps.colorize(mask, '#20104c','#fff276',mid='#ef4154',midpoint=120)
    overlay = Image.blend(small.convert('L').convert('RGB'),colors,.64)
    return dict(Heatmap=encode(overlay))

def analyze(raw, explain=False, portrait=False):
    start = time.perf_counter()
    try:
        with Image.open(io.BytesIO(raw),formats=['JPEG','PNG','WEBP']) as src:
            if src.width*src.height > 25000000 or getattr(src,'is_animated',False):
                raise HTTPException(422,'Choose a still image up to 25 megapixels.')
            enhance=use_detail(src)
            compressed = compressed_portrait_input(src)
            fmt = src.format
            notes = limitations(src)
            meta = {name:str(src.getexif()[tag])[:100] for tag,name in [(271,'Make'),(272,'Camera'),(305,'Software'),(306,'Date')] if tag in src.getexif()}
            im = rgb(src)
            workflow = workflow_hint(src) if not explain or explain == "false" else None
    except (ValueError,TypeError,OSError,SyntaxError,Image.DecompressionBombError):
        raise HTTPException(422,'Choose a valid JPG, PNG or WebP image.')
    if explain=='signal':
        return maps(im,None)
    with lock:
        if explain=='heat':
            return maps(im,detectra_tensor(im),True)
        if explain in ('tiles', 'regions'):
            return diagnostics(im, include_jpeg=explain == 'tiles')
        pred = annotate(
            assess(im, enhance), portrait=portrait, compressed=compressed,
            tiny=enhance and max(im.size) <= 128,
        )
    pred["explanation"] = explain_verdict(pred)
    source = credentials(raw, fmt)
    if workflow:
        source["workflow"] = workflow
    return dict(**pred, credentials=source, limitations=notes,
                format=fmt,width=im.width,height=im.height,meta=meta,
                ms=round(1000*(time.perf_counter()-start)))

@app.post('/api/scan')
async def scan(request:Request, explain:str='false', portrait:bool=False):
    if request.headers.get('content-type') != 'application/octet-stream':
        raise HTTPException(415,'Expected an image upload.')
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>LIMIT:
            raise HTTPException(413,f'Choose a file up to {LIMIT // 1024**2} MiB.')
        raw.extend(chunk)
    try:
        return await run_in_threadpool(analyze, raw, explain, portrait)
    except InvalidModelOutput as exc:
        raise HTTPException(503, 'A detector returned an invalid score. Please retry.') from exc

app.mount('/',StaticFiles(directory=ROOT/'dist', html=True,check_dir=False))

if __name__ == '__main__':
    import uvicorn
    load("small")
    load("s-gehring")
    uvicorn.run(app,host='127.0.0.1',port=8765,access_log=False)
