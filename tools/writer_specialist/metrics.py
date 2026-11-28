"""Explicit binary morphology metrics, and bounded differentiable image losses."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt, binary_dilation, label


def skeleton(mask):
    """Zhang-Suen thinning, not an ink-IoU proxy."""
    a=np.pad(mask.astype(np.uint8),1)
    while True:
        changed=False
        for step in (0,1):
            p=[a[:-2,1:-1],a[:-2,2:],a[1:-1,2:],a[2:,2:],
               a[2:,1:-1],a[2:,:-2],a[1:-1,:-2],a[:-2,:-2]]
            n=sum(p);trans=sum((p[i]==0)&(p[(i+1)%8]==1) for i in range(8))
            c=a[1:-1,1:-1]
            if step==0:extra=(p[0]*p[2]*p[4]==0)&(p[2]*p[4]*p[6]==0)
            else:extra=(p[0]*p[2]*p[6]==0)&(p[0]*p[4]*p[6]==0)
            remove=(c==1)&(n>=2)&(n<=6)&(trans==1)&extra
            if remove.any():c[remove]=0;changed=True
        if not changed:break
    return a[1:-1,1:-1].astype(bool)


def morphology(gt, pred):
    # grayscale inputs in [0,1], dark ink.
    a=np.asarray(gt)<.5;b=np.asarray(pred)<.5
    sa=skeleton(a);sb=skeleton(b)
    wa=2*distance_transform_edt(a)[sa];wb=2*distance_transform_edt(b)[sb]
    thin=sa&(2*distance_transform_edt(a)<=4)
    near=binary_dilation(b,iterations=1)
    q=lambda x:np.quantile(x,[.1,.5,.9]).tolist() if x.size else [0.,0.,0.]
    return dict(gt_width_p10_p50_p90=q(wa),pred_width_p10_p50_p90=q(wb),
                skeleton_recall_2px=float((sa&binary_dilation(sb,iterations=2)).sum()/max(sa.sum(),1)),
                gt_thin_skeleton_pixels=int(thin.sum()),
                thin_ink_recall_1px=float((thin&near).sum()/thin.sum()) if thin.any() else 1.,
                thin_loss_1px=float((thin&~near).sum()/max(thin.sum(),1)),
                ink_iou=float((a&b).sum()/max((a|b).sum(),1)),
                gt_components=int(label(a)[1]),pred_components=int(label(b)[1]))


def image_losses(pred,gt):
    # Mild low-pass removes scanner speckles before width and frequency targets.
    weights=pred.new_tensor([.299,.587,.114])[None,:,None,None]
    p=(((pred.float()+1)*.5)*weights).sum(1,keepdim=True)
    q=(((gt.float()+1)*.5)*weights).sum(1,keepdim=True)
    p=F.avg_pool2d(F.pad(p.clamp(0,1),(1,1,1,1),mode='replicate'),3,1)
    q=F.avg_pool2d(F.pad(q.clamp(0,1),(1,1,1,1),mode='replicate'),3,1)
    ip=1-p;iq=1-q
    def widths(ink):
        mass=ink.sum((2,3)).clamp_min(1)
        return torch.stack([(-F.max_pool2d(-ink,k,1,k//2)).sum((2,3))/mass
                            for k in (1,3,5,7,9)],-1)
    width=F.smooth_l1_loss(widths(ip),widths(iq))
    # Patchwise focal frequency loss, detached normalized focal weights.
    def patches(x):return x.unfold(2,64,64).unfold(3,64,64).contiguous()
    diff=torch.fft.rfft2(patches(p),norm='ortho')-torch.fft.rfft2(patches(q),norm='ortho')
    distance=diff.abs().square()
    focal=distance.detach().sqrt()
    focal=focal/focal.amax((-2,-1),keepdim=True).clamp_min(1e-8)
    freq=(focal*distance).mean()
    return width,freq
