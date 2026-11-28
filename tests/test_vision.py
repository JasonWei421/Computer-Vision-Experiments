import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from classification import CIFARLightResNet
from denoising import DenoiseNetwork,psnr
from voc import convert
torch.set_num_threads(2)
class Tests(unittest.TestCase):
    def test_classifier(self):
        model=CIFARLightResNet();z=model(torch.randn(2,3,32,32));self.assertEqual(tuple(z.shape),(2,10));z.sum().backward();self.assertTrue(torch.isfinite(model.conv1.weight.grad).all())
    def test_denoiser(self):
        model=DenoiseNetwork(depth=3,n_channels=8).eval();x=torch.rand(2,1,16,16);self.assertEqual(tuple(model(x).shape),tuple(x.shape))
    def test_psnr(self):self.assertAlmostEqual(psnr(np.zeros((2,2)),np.ones((2,2))*.1),20.,places=5)
    def test_voc_conversion_and_difficult(self):
        xml='<annotation><size><width>100</width><height>100</height></size><object><name>person</name><difficult>1</difficult><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>100</xmax><ymax>100</ymax></bndbox></object></annotation>'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.xml';p.write_text(xml);self.assertEqual(convert(p),[]);parts=convert(p,True)[0].split();self.assertEqual(parts[0],'14');np.testing.assert_allclose(list(map(float,parts[1:])),[.5,.5,1,1])
if __name__=='__main__':unittest.main()
