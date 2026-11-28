import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize
from tools.diag.common import ocr_setup, ocr_score


def ink(gray):
    mask = gray < .5
    return ~mask if mask.mean() > .5 else mask


def structural(pred, target):
    a, b = ink(pred), ink(target)
    union = np.logical_or(a, b).sum()
    iou = float(np.logical_and(a, b).sum() / max(1, union))
    sa, sb = skeletonize(a), skeletonize(b)
    precision = ((ndi.distance_transform_edt(~sb) <= 1) & sa).sum() / max(1, sa.sum()) if sb.any() else 0.
    recall = ((ndi.distance_transform_edt(~sa) <= 1) & sb).sum() / max(1, sb.sum()) if sa.any() else 0.
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    def width(mask, sk):
        values = (2 * ndi.distance_transform_edt(mask))[sk]
        return float(np.median(values)) if len(values) else 0.
    return iou, float(f1), width(a, sa), abs(width(a, sa) - width(b, sb))


def bootstrap(values):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(20261116)
    draws = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
    return dict(mean=float(values.mean()), ci95=[float(v) for v in np.quantile(draws, [.025, .975])])


class Metrics:
    def __init__(self):
        import lpips
        self.lp = lpips.LPIPS(net='alex', verbose=False).cuda().eval().requires_grad_(False)
        self.ocr, self.vocab = ocr_setup('cuda')

    @torch.no_grad()
    def perceptual(self, a, b):
        return self.lp(a.float().cuda(), b.float().cuda()).flatten().cpu().numpy()

    @torch.no_grad()
    def score(self, pred, gt, chars):
        pred = pred.float().clamp(-1, 1).cpu()
        gt = gt.float().cpu()
        rgb = ((pred + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
        gt_rgb = ((gt + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
        gray = [np.asarray(Image.fromarray(v).convert('L'), dtype=np.float32) / 255 for v in rgb]
        target = [np.asarray(Image.fromarray(v).convert('L'), dtype=np.float32) / 255 for v in gt_rgb]
        per = {k: [] for k in ('ssim', 'ink_iou', 'skel_f1_tol1', 'width', 'width_abs_error')}
        for a, b in zip(gray, target):
            per['ssim'].append(float(structural_similarity(a, b, data_range=1.)))
            iou, skel, width, error = structural(a, b)
            for k, v in zip(('ink_iou', 'skel_f1_tol1', 'width', 'width_abs_error'), (iou, skel, width, error)):
                per[k].append(v)
        per['lpips'] = np.concatenate([self.perceptual(pred[i:i+8], gt[i:i+8]) for i in range(0, len(pred), 8)]).tolist()
        per['mse_minus1_1'] = (pred-gt).square().flatten(1).mean(1).tolist()
        arrays = []
        for value in rgb:
            im = Image.fromarray(value).convert('L').resize((32, 32), Image.Resampling.BICUBIC)
            arrays.append(np.asarray(im, dtype=np.float32) / 127.5 - 1)
        ocr = ocr_score(self.ocr, arrays, chars, self.vocab, device='cuda')
        summary = {k: float(np.mean(v)) for k, v in per.items()}
        summary.update(n=len(pred), ocr=ocr)
        return summary, per, rgb
