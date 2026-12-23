"""Route only visibly quantized JPEGs smaller than Detectra's native frame to the detail scorer."""
from scorer import classify as full_frame, verdict
from robust import classify as detail
from PIL import Image
import io

def use_detail(src):
    tables=getattr(src,'quantization',None) or {}
    luminance=tables.get(0,())
    return (src.format=='JPEG' and max(src.size)<384 and len(luminance)==64
            and sum(luminance)/64>=10)

def predict(im,enhance):
    if enhance:
        return dict(**detail(im),enhanced=True)
    result=full_frame(im)
    return dict(**result,full=result['models']['Detectra'],detail=None,enhanced=False)

def compare_jpeg(im):
    jpeg=io.BytesIO()
    im.save(jpeg,'JPEG',quality=65,subsampling=2)
    with Image.open(jpeg) as src:
        return predict(src.convert('RGB'),use_detail(src))['ai']

def assess(im, enhance):
    result = predict(im, enhance)
    if enhance and max(im.size) <= 128:
        result.update(verdict='Inconclusive', reason='This compressed thumbnail has too little detail for a reliable verdict. Try the original image.')
    elif result['verdict'] == 'Inconclusive':
        original = result['ai']
        jpeg = compare_jpeg(im)
        combined = .25 * original + .75 * jpeg
        result.update(ai=combined, original=original, check=jpeg, verdict=verdict(combined))
        if (original >= .5) != (combined >= .5):
            result.update(verdict='Inconclusive', reason='The second pass changed which way the score leaned. DeepShield could not determine the source.')
    return result
