import numpy as np

from tools.stroke_repair.evaluate import image_metrics
from tools.stroke_repair.postprocess import defect_regions

m = np.zeros((64, 64), bool)
m[30:34, 10:30] = True
m[30:34, 34:54] = True
r = defect_regions(m)
r255 = defect_regions((m * 255).astype(np.uint8))
print("bool regions", int(r.sum()), "0/255 regions", int(r255.sum()), "agree", bool((r == r255).all()))

gt = np.full((96, 96), 255, np.uint8)
gt[20:70, 20:25] = 0
gt[20:25, 20:70] = 0
print("identical missing", image_metrics(gt.copy(), gt)["missing_skeleton_1px"])
print("shifted missing", image_metrics(np.roll(gt, 5, axis=1), gt)["missing_skeleton_1px"])
