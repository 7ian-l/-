from pathlib import Path
import argparse, random, json
import numpy as np
import rasterio
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt

class PairSet(Dataset):
    def __init__(self, image_dir, mask_dir, size=256):
        self.image_dir, self.mask_dir, self.size = Path(image_dir), Path(mask_dir), size
        self.images = sorted(self.image_dir.glob('*.tif'))
        if not self.images: raise FileNotFoundError(f'No .tif files in {image_dir}')
        missing = [p.name for p in self.images if not (self.mask_dir / p.name).exists()]
        if missing: raise FileNotFoundError(f'Missing masks, e.g. {missing[:5]}')
    def __len__(self): return len(self.images)
    def __getitem__(self, i):
        p=self.images[i]
        with rasterio.open(p) as src:
            x=src.read().astype('float32')
        with rasterio.open(self.mask_dir/p.name) as src:
            y=src.read(1).astype('float32')
        # Expect RGB or more bands. Keep first three; per-image robust scaling.
        x=x[:3]
        lo,hi=np.percentile(x,[2,98]); x=np.clip((x-lo)/(hi-lo+1e-6),0,1)
        x=torch.from_numpy(x.copy()); y=torch.from_numpy((y>0).astype('float32')[None])
        x=nn.functional.interpolate(x[None],(self.size,self.size),mode='bilinear',align_corners=False)[0]
        y=nn.functional.interpolate(y[None],(self.size,self.size),mode='nearest')[0]
        return x,y,p.name

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(True),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(True))
    def forward(self,x): return self.net(x)
class UNet(nn.Module):
    def __init__(self,base=32):
        super().__init__(); self.pool=nn.MaxPool2d(2); self.e1=Block(3,base); self.e2=Block(base,base*2); self.e3=Block(base*2,base*4); self.e4=Block(base*4,base*8); self.mid=Block(base*8,base*16)
        self.u4=nn.ConvTranspose2d(base*16,base*8,2,2); self.d4=Block(base*16,base*8); self.u3=nn.ConvTranspose2d(base*8,base*4,2,2); self.d3=Block(base*8,base*4); self.u2=nn.ConvTranspose2d(base*4,base*2,2,2); self.d2=Block(base*4,base*2); self.u1=nn.ConvTranspose2d(base*2,base,2,2); self.d1=Block(base*2,base); self.out=nn.Conv2d(base,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); d=self.e4(self.pool(c)); z=self.mid(self.pool(d))
        z=self.d4(torch.cat([self.u4(z),d],1)); z=self.d3(torch.cat([self.u3(z),c],1)); z=self.d2(torch.cat([self.u2(z),b],1)); z=self.d1(torch.cat([self.u1(z),a],1)); return self.out(z)

def scores(logits,y):
    p=logits.sigmoid()>.5; y=y>.5; tp=(p&y).sum().item(); fp=(p&~y).sum().item(); fn=(~p&y).sum().item(); tn=(~p&~y).sum().item(); eps=1e-8
    return {'precision':tp/(tp+fp+eps),'recall':tp/(tp+fn+eps),'f1':2*tp/(2*tp+fp+fn+eps),'iou':tp/(tp+fp+fn+eps),'oa':(tp+tn)/(tp+tn+fp+fn+eps)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',required=True,help='Root folder containing 训练样本/ and 测试数据/'); ap.add_argument('--epochs',type=int,60); ap.add_argument('--batch-size',type=int,8); ap.add_argument('--size',type=int,256); ap.add_argument('--lr',type=float,1e-3); ap.add_argument('--seed',type=int,42); ap.add_argument('--loss',choices=['bce','bce_dice'],default='bce_dice'); ap.add_argument('--out',default='runs/unet'); args=ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    root=Path(args.root); ds=PairSet(root/'训练样本'/'train_data',root/'训练样本'/'train_label',args.size)
    nval=max(1,int(.2*len(ds))); tr,va=random_split(ds,[len(ds)-nval,nval],generator=torch.Generator().manual_seed(args.seed))
    train=DataLoader(tr,batch_size=args.batch_size,shuffle=True,num_workers=0); valid=DataLoader(va,batch_size=args.batch_size,shuffle=False,num_workers=0)
    device='cuda' if torch.cuda.is_available() else 'cpu'; model=UNet().to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr); bce=nn.BCEWithLogitsLoss(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); best=-1; patience=10; stale=0; hist={'train_loss':[],'val_iou':[]}
    for epoch in range(args.epochs):
        model.train(); losses=[]
        for x,y,_ in train:
            x,y=x.to(device),y.to(device); logits=model(x); loss=bce(logits,y)
            if args.loss=='bce_dice':
                prob=logits.sigmoid(); dice=1-(2*(prob*y).sum((1,2,3))+1)/(prob.sum((1,2,3))+y.sum((1,2,3))+1); loss=loss+dice.mean()
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval(); vals=[]
        with torch.no_grad():
            for x,y,_ in valid: vals.append(scores(model(x.to(device)),y.to(device))['iou'])
        viou=float(np.mean(vals)); hist['train_loss'].append(float(np.mean(losses))); hist['val_iou'].append(viou); print(f'{epoch+1}: loss={hist["train_loss"][-1]:.4f} val_iou={viou:.4f}')
        if viou>best: best=viou; stale=0; torch.save(model.state_dict(),out/'best.pt')
        else: stale+=1
        if stale>=patience: break
    with open(out/'history.json','w') as f: json.dump(hist,f,indent=2)
    plt.plot(hist['train_loss'],label='train loss'); plt.plot(hist['val_iou'],label='val IoU'); plt.legend(); plt.savefig(out/'curves.png',dpi=160); plt.close()
    # Test set is accessed once, after model selection is complete.
    test=PairSet(root/'测试数据'/'data',root/'测试数据'/'label',args.size); loader=DataLoader(test,batch_size=1,shuffle=False); model.load_state_dict(torch.load(out/'best.pt',map_location=device)); model.eval(); all_s=[]; vis=out/'visuals'; vis.mkdir(exist_ok=True)
    with torch.no_grad():
        for i,(x,y,name) in enumerate(loader):
            logits=model(x.to(device)); all_s.append(scores(logits,y.to(device))); pred=(logits.sigmoid()[0,0].cpu().numpy()>.5); img=x[0].permute(1,2,0).numpy(); gt=y[0,0].numpy();
            if i<3:
                fig,ax=plt.subplots(1,3,figsize=(12,4)); ax[0].imshow(img); ax[1].imshow(gt,cmap='gray'); ax[2].imshow(pred,cmap='gray'); [a.axis('off') for a in ax]; fig.savefig(vis/f'{Path(name[0]).stem}.png',bbox_inches='tight'); plt.close(fig)
    metrics={k:float(np.mean([s[k] for s in all_s])) for k in all_s[0]}; (out/'test_metrics.json').write_text(json.dumps(metrics,indent=2)); print('Test:',metrics)
if __name__=='__main__': main()

