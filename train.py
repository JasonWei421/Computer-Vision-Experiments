"""Portable training entry point; all real downloads require an explicit flag."""
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import TensorDataset,DataLoader
from classification import CIFARLightResNet,set_seed
from denoising import DenoiseNetwork
def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['classification','denoising'],default='classification');p.add_argument('--synthetic',action='store_true');p.add_argument('--data',type=Path);p.add_argument('--download',action='store_true');p.add_argument('--epochs',type=int,default=1);p.add_argument('--output',type=Path,default=Path('outputs/model.pt'));a=p.parse_args()
    if a.epochs<1:p.error('epochs must be positive')
    torch.set_num_threads(2);set_seed(42)
    if a.synthetic:
        if a.task=='classification':data=TensorDataset(torch.rand(16,3,32,32),torch.arange(16)%10)
        else:
            clean=torch.rand(16,1,16,16);noisy=(clean+.1*torch.randn_like(clean)).clamp(0,1);data=TensorDataset(noisy,noisy-clean)
    elif a.task=='classification' and a.data:
        from torchvision.datasets import CIFAR10
        from torchvision.transforms import Compose,ToTensor,Normalize
        data=CIFAR10(str(a.data),train=True,download=a.download,transform=Compose([ToTensor(),Normalize((.4914,.4822,.4465),(.2023,.1994,.2010))]))
    elif a.task=='denoising' and a.data:
        import numpy as np
        with np.load(a.data,allow_pickle=False) as z:noisy=torch.from_numpy(z['noisy']).float();clean=torch.from_numpy(z['clean']).float()
        if noisy.shape!=clean.shape or noisy.ndim!=4 or noisy.shape[1]!=1:p.error('Expected matching [N,1,H,W] clean/noisy images')
        data=TensorDataset(noisy,noisy-clean)
    else:p.error('Provide --synthetic or --data')
    model=CIFARLightResNet() if a.task=='classification' else DenoiseNetwork(depth=3 if a.synthetic else 12,n_channels=8 if a.synthetic else 64)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3);criterion=torch.nn.CrossEntropyLoss() if a.task=='classification' else torch.nn.MSELoss();history=[]
    for epoch in range(a.epochs):
        model.train();total=0.;count=0
        for x,y in DataLoader(data,batch_size=8,shuffle=True):
            opt.zero_grad();loss=criterion(model(x),y);loss.backward();opt.step();total+=loss.item()*len(x);count+=len(x)
        history.append(total/count)
    a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(model.state_dict(),a.output)
    print(json.dumps({'synthetic':a.synthetic,'task':a.task,'training_loss':history,'seed':42,'note':'No held-out accuracy or PSNR inferred from training loss'}))
if __name__=='__main__':main()
