import io
from functools import lru_cache
import numpy as np
from PIL import Image, ImageOps

def decode(raw):
    with Image.open(io.BytesIO(raw), formats=['PNG','JPEG']) as im:
        if im.width*im.height > 16000000:
            raise ValueError('Image too large')
        return ImageOps.exif_transpose(im).convert('RGB')

def spectral(im):
    x = np.asarray(im.convert('L').resize((32,32)), dtype=float)/255
    power = np.abs(np.fft.fftshift(np.fft.fft2(x-x.mean())))**2
    log = np.log1p(power)
    y,z = np.indices(x.shape)-16
    rings = np.hypot(y,z).astype(int)
    bands = [log[rings==i].mean() for i in range(1,23)]
    stats = [x.mean(),x.std(),np.abs(np.diff(x,axis=0)).mean(),
             np.abs(np.diff(x,axis=1)).mean(),power[rings>=10].sum()/(power.sum()+1e-9)]
    return np.array(stats+bands), Image.fromarray((255*log/(log.max()+1e-9)).astype('uint8'))

@lru_cache(maxsize=1)
def backbone():
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    weights = ResNet18_Weights.DEFAULT
    net = resnet18(weights=weights)
    net.fc = torch.nn.Identity()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return net.eval().to(device), weights.transforms(), device

def features(images, mode):
    fft = np.stack([spectral(i)[0] for i in images])
    if mode=='fft':
        return fft
    import torch
    net,transform,device = backbone()
    with torch.no_grad():
        batch = torch.stack([transform(i) for i in images]).to(device)
        cnn = net(batch).cpu().numpy()
    return cnn if mode=='cnn' else np.column_stack([cnn,fft])
