import unittest
from fastapi.testclient import TestClient
from app import app, verdict, LIMIT

class Tests(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(verdict(.8),'AI signal detected')
        self.assertEqual(verdict(.2),'Low AI signal')
        self.assertEqual(verdict(.5),'Inconclusive')

    def test_limits(self):
        with TestClient(app) as c:
            for raw,code in [(b'not an image',422),(b'x'*(LIMIT+1),413)]:
                r=c.post('/api/scan',content=raw,headers={'Content-Type':'application/octet-stream'})
                self.assertEqual(r.status_code,code)
            self.assertEqual(c.post('/api/scan',content=b'').status_code,415)
            self.assertEqual(c.get('/model.onnx').status_code,404)
            self.assertEqual(c.get('/',headers={'Host':'example.org'}).status_code,400)


class ImageTests(unittest.TestCase):
    def test_frequency(self):
        import numpy as np
        from PIL import Image
        from app import spectrum_image
        stripes = np.tile([0,0,255,255], (128,32)).astype('uint8')
        freq = np.asarray(spectrum_image(Image.fromarray(stripes)))
        self.assertEqual(np.argwhere(freq==255).tolist(),[[64,32],[64,96]])
        self.assertEqual(np.asarray(spectrum_image(Image.new('L',(32,32),128))).max(),0)

    def test_heatmap_tracks_masked_region(self):
        import numpy as np
        from PIL import Image
        from unittest.mock import patch
        from app import maps
        with patch('app.margin',side_effect=lambda x:float(x[190,190,0])+30),patch('app.encode',side_effect=lambda x:x):
            result=maps(Image.new('RGB',(384,384),'gray'),np.ones((384,384,3)),True)['Heatmap']
            self.assertGreater(result.getpixel((190,190))[0],result.getpixel((20,20))[0]+100)

class CoverageTests(unittest.TestCase):
    def test_both_passes_see_all_corners(self):
        from app import analyze
        from PIL import Image, ImageDraw
        from unittest.mock import patch
        import io
        for size in [(1920,1080),(800,1600),(3600,400),(512,512)]:
            im=Image.new('RGB',size,'gray')
            draw=ImageDraw.Draw(im)
            for u,v,c in [(0,0,'red'),(1,0,'lime'),(0,1,'blue'),(1,1,'white')]:
                x,y=u*(im.width-1),v*(im.height-1)
                draw.rectangle((x-50,y-50,x+50,y+50),fill=c)
            buf=io.BytesIO()
            im.save(buf,'PNG')
            with patch('scorer.f.secondary',return_value=0),patch('scorer.f.detectra_margin',return_value=2) as det,patch('scorer.f.small_margin',return_value=2) as guard:
                analyze(buf.getvalue())
                for mock,side in [(det,384),(guard,224)]:
                    mock.assert_called_once()
                    t=mock.call_args.args[0]
                    self.assertEqual(t.shape,(side,side,3))
                    for r,c,expected in [(0,0,0),(0,-1,1),(-1,0,2)]:
                        self.assertEqual(t[r,c].argmax(),expected)
                        self.assertGreater(t[r,c,expected],.8)
                    self.assertGreater(min(t[-1,-1]),.8)

    def test_rectangular_heatmap_localizes_edge(self):
        from app import analyze
        from PIL import Image
        from unittest.mock import patch
        import io
        buf=io.BytesIO()
        Image.new('RGB',(1200,600),'white').save(buf,'PNG')
        with patch('app.margin',side_effect=lambda x:float(x[-1,0,0])),patch('app.encode',side_effect=lambda im:im):
            heat=analyze(buf.getvalue(),'heat')['Heatmap']
        self.assertEqual(heat.size,(640,320))
        self.assertGreater(heat.getpixel((0,319))[0],heat.getpixel((320,160))[0]+100)

class EnsembleTests(unittest.TestCase):
    def test_coverage(self):
        import tiles
        import numpy as np
        for w,h in [(100,100),(331,91),(97,537),(8,9),(1,1)]:
            counts=np.zeros((h,w))
            for l,t,r,b in tiles.boxes(w,h):
                self.assertTrue(0<=l<r<=w and 0<=t<b<=h)
                counts[t:b,l:r]+=1
            self.assertGreaterEqual(counts.min(),1)
            self.assertEqual(counts[h//2,w//2],4)

    def test_ensemble(self):
        from scorer import classify
        from PIL import Image
        from unittest.mock import patch
        from math import log
        with patch('scorer.f.detectra_margin',return_value=log(4)),patch('scorer.f.small_margin',return_value=-log(4)):
            result=classify(Image.new('RGB',(500,350)))
        self.assertAlmostEqual(result['ai'],.56)
        self.assertEqual(result['verdict'],'Inconclusive')

    def test_diagnostics(self):
        from app import diagnostics
        from PIL import Image
        from unittest.mock import patch
        with patch('app.margin',side_effect=[-1,0,1,2]),patch('app.compare_jpeg',return_value=.5):
            result=diagnostics(Image.new('RGB',(700,300)))
        self.assertEqual(result['regions'],sorted(result['regions']))
        self.assertEqual(len(result['regions']),4)
        self.assertEqual(result['check'],.5)

    def test_cutoffs(self):
        self.assertEqual(verdict(.65),'AI signal detected')
        self.assertEqual(verdict(.35),'Low AI signal')
        self.assertEqual(verdict(.3501),'Inconclusive')
        self.assertEqual(verdict(.6499),'Inconclusive')



class CompressionTests(unittest.TestCase):
    def test_detail_keeps_full_frame_contribution(self):
        from robust import classify
        from PIL import Image
        from unittest.mock import patch
        from math import log
        with patch('robust.f.secondary',return_value=log(4)), patch('robust.baseline',return_value={'models':{'Detectra':.4,'Guard Small':.3},'ai':.36}):
            result=classify(Image.new('RGB',(512,320)))
        self.assertAlmostEqual(result['ai'],.48)
        self.assertAlmostEqual(result['models']['Detectra'],.5)
        self.assertEqual(result['verdict'],'Inconclusive')

    def test_recompression_preserves_dimensions(self):
        from PIL import Image
        from unittest.mock import patch
        from app import diagnostics
        with patch('app.margin',return_value=0),patch('routing.predict',side_effect=lambda im,enhance:{'ai':float(im.size==(2100,600))}):
            self.assertEqual(diagnostics(Image.new('RGB',(2100,600)))['check'],1)

    def test_jpeg_gate(self):
        import io
        from PIL import Image
        from routing import use_detail
        for size,quality,expected in [((256,256),85,True),((320,196),75,True),((320,196),95,False),((384,200),70,False),((400,400),65,False)]:
            buf=io.BytesIO()
            Image.new('RGB',size).save(buf,'JPEG',quality=quality)
            self.assertEqual(use_detail(Image.open(buf)),expected)
        self.assertFalse(use_detail(Image.new('RGB',(128,128))))

class SecondPassTests(unittest.TestCase):
    def test_uncertain_recheck_and_disagreement(self):
        from routing import assess
        from PIL import Image
        from unittest.mock import patch
        for original, expected in [(.46, 'Low AI signal'), (.55, 'Inconclusive')]:
            with patch('routing.predict', return_value={'ai':original,'verdict':'Inconclusive'}), patch('routing.compare_jpeg',return_value=.1):
                result = assess(Image.new('RGB',(400,400)),False)
                self.assertEqual(result['verdict'], expected)
                self.assertAlmostEqual(result['ai'], .25*original+.075)
