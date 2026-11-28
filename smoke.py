import json,torch
from classification import CIFARLightResNet
from denoising import DenoiseNetwork
torch.set_num_threads(2)
with torch.no_grad():
    classifier=CIFARLightResNet().eval();denoiser=DenoiseNetwork(depth=3,n_channels=8).eval()
    print(json.dumps({'synthetic':True,'classifier_shape':list(classifier(torch.zeros(2,3,32,32)).shape),'denoiser_shape':list(denoiser(torch.zeros(2,1,16,16)).shape),'note':'Shape verification, not trained model quality'}))
