# S4 G/T/B route module

`src/unet/s4_route` is an isolated integration point for the agile S4 branch. It does not alter `LatentUNet` or any existing checkpoint key. A caller registers the hidden widths it wants to instrument, computes the route conditions (`G`, `T`, `B`) and applies the bank at that block:

```python
from src.unet.s4_route import S4RouteBank

routes = S4RouteBank({"encoder.1": 256, "middle": 384, "decoder.1": 256}, cond_dim=512, rank=8)
h = routes(h, t, {"G": g_cond, "T": t_cond, "B": b_cond}, "middle", step)
```

Every `up` projection is zero initialized, so a fresh bank is exactly identity at step zero. The three branches remain separate in the state dict and optimizer group, which allows the G/T/B windows to be measured independently. The default windows are G `[0.45, 0.85]`, T `[0.25, 0.70]`, and B `[0.10, 0.45]`. `TimeWindowSchedule.lr_scale(step)` returns `1.0` before step 10,000 and `0.1` afterwards for a post-lock fine-tuning group.

`GradientBudget` implements the plan's auxiliary gradient schedule: 0 to 1% during steps 0 to 1,000, a ramp to 3% by step 5,000, then a fixed 3%. It scales only the route gradients and returns GPU-resident diagnostics. Use `assert_route_gradients` at the first auxiliary step to fail fast when a route has no finite signal.

Run the real tensor smoke check with:

```powershell
python -m src.unet.s4_route.smoke
```

The smoke checks exact zero initialization, all three time windows, finite nonzero route gradients and the measured budget ratio. It uses CUDA when available and otherwise uses the same tensor path on CPU; it is not a training result.
