"""Frozen S4 with writer-gated spatial adapters; no global core edits."""
import torch
from torch import nn
from torch.nn import functional as F
from src.unet.blocks import timestep_embedding
from src.unet.style.representations import StyleState


class Residual(nn.Module):
    def __init__(self, channels, extra=0, rank=32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels + extra, rank, 1), nn.SiLU(),
                                 nn.Conv2d(rank, channels, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, extra=None):
        return self.net(x if extra is None else torch.cat((x, extra), 1))


class WriterModel(nn.Module):
    std_soft_cond = True
    use_glyph_cond = True
    in_channels = out_channels = 4

    def __init__(self, original, writer, content=False):
        super().__init__()
        self.original = original.eval().requires_grad_(False)
        self.target = writer
        self.num_writers = original.num_writers
        self.num_scripts = original.num_scripts
        self.row = nn.Parameter(original.style_representation.table.weight[writer].detach().clone())
        self.style = nn.ModuleList([Residual(c, d) for c, d in zip((192,384,576),(64,128,192))])
        self.content = nn.ModuleList([Residual(c, rank=32) for c in (128,192)]) if content else None

    def train(self, mode=True):
        super().train(mode)
        self.original.eval()
        return self

    def adapter_state(self):
        return {k:v.detach().cpu().clone() for k,v in self.state_dict().items()
                if not k.startswith('original.')}

    def load_adapter(self, values):
        missing, extra = self.load_state_dict(values, strict=False)
        assert not extra and all(k.startswith('original.') or k.startswith('content.') for k in missing)

    def representation(self, w, pyramid, g, indices):
        r = self.original.style_representation
        assert r.kind == 2
        valid = (w >= 0) & (w < self.num_writers)
        vector = r.table(torch.where(valid, w, self.num_writers))
        vector = vector.index_copy(0, indices, self.row[None].expand(len(indices), -1))
        a = r.project(vector)[:,:,None,None]
        fields = tuple(F.group_norm(f(p)*a,1) for f,p in zip(r.local,pyramid))
        tokens = r.pool(fields)
        return StyleState(tokens.mean(1),tokens,fields,valid)

    def forward(self,x,t,y_callig,y_char=None,g=None,y_script=None,
                condition_dropped=False,drop_path_scale=None,**unused):
        w = y_callig
        b = self.original.backbone
        if self.training and not condition_dropped:
            all_drop = torch.rand(len(x),device=x.device) < b.drop_all
            wd = all_drop | (torch.rand(len(x),device=x.device) < self.original.drop_writer)
            sd = all_drop | (torch.rand(len(x),device=x.device) < b.drop_script)
            w = torch.where(wd,self.num_writers,w)
            y_script = torch.where(sd,self.num_scripts,y_script)
        indices = torch.where(w == self.target)[0]
        # Original implementation for batches without the target, including CFG null.
        if not len(indices):
            return self.original(x,t,w,y_char,g=g,y_script=y_script,
                                 condition_dropped=True,drop_path_scale=drop_path_scale)
        old_writer = b.writer(torch.full_like(w,self.num_writers))
        conds = b._compute_stage_conditions(timestep_embedding(t),old_writer,b.script(y_script))
        pyramid = [b.std_stem(g)]
        for i,down in enumerate(b.std_down):
            p = b.act(down(pyramid[-1]))
            if self.content is not None:
                sub = p.index_select(0,indices)
                p = p.index_copy(0,indices,sub+self.content[i](sub))
            pyramid.append(p)
        state = self.representation(w,pyramid,g,indices)

        def injection(scale):
            def apply(h, st, std, ignored_scale):
                h = self.original.style_injections[scale](h,st,std,scale)
                sub = h.index_select(0,indices)
                delta = self.style[scale](sub,std.index_select(0,indices))
                return h.index_copy(0,indices,sub+delta)
            return apply

        h=b.input(x);skips=[]
        for i,stage in enumerate(b.encoder):
            h=stage(h+b.std_proj[i](pyramid[i]),conds[i],old_writer,drop_path_scale)
            skips.append(h)
            if i<2:h=b.down[i](h)
        h=b.middle_attn(b.middle1(h,conds[2],old_writer,drop_path_scale))
        h=b.middle2(h,conds[2],old_writer,drop_path_scale,
                    style_context=(injection(2),state,pyramid[2],2))
        for i in (2,1,0):
            ctx=(injection(i),state,pyramid[i],i) if i<2 else None
            h=b.decoder[i](torch.cat((h,skips[i]),1),conds[i],old_writer,
                           drop_path_scale,style_context=ctx)
            if i:h=b.up[i-1](F.interpolate(h,scale_factor=2,mode='nearest'))
        return b.output(h)

    def forward_with_cfg(self,x,t,y_callig,y_char=None,cfg_scale=1.,**kw):
        assert not self.training
        cond=self(x,t,y_callig,y_char,**kw)
        if cfg_scale == 1:return cond
        null=self(x,t,torch.full_like(y_callig,self.num_writers),y_char,**kw)
        return null+cfg_scale*(cond-null)


@torch.no_grad()
def verify_isolation(model):
    """Mixed batch tests the copied path, with deliberately nonzero adapters."""
    saved=model.adapter_state()
    model.eval()
    w=torch.arange(model.num_writers+1,device='cuda')
    x=torch.randn(len(w),4,32,32,device='cuda')
    g=torch.rand(len(w),1,64,64,device='cuda')
    t=torch.full((len(w),),500.,device='cuda');s=w%3
    ref=model.original(x,t,w,g=g,y_script=s,condition_dropped=True)
    initial=model(x,t,w,g=g,y_script=s,condition_dropped=True)
    zero_equal=torch.equal(ref,initial)
    # Existing learned adapters need not match target outputs.
    for name,p in model.named_parameters():
        if not name.startswith('original.'):p.add_(torch.randn_like(p)*.005)
    changed=model(x,t,w,g=g,y_script=s,condition_dropped=True)
    mask=w!=model.target
    exact=torch.equal(ref[mask],changed[mask])
    delta=float((ref[mask]-changed[mask]).abs().max())
    model.load_adapter(saved)
    assert exact, f'non-target drift: {delta}'
    return dict(non_target_bitwise_equal=exact,max_non_target_delta=delta,
                initial_all_equal=zero_equal)
