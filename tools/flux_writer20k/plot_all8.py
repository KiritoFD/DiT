"""Standalone eight-writer metric plots from completed, measured results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT=Path('assets/flux_writer20k_20261117/all8_test200_20261121')


def main():
    data=json.loads((ROOT/'all_metrics.json').read_text(encoding='utf-8'))
    results=data['results'];assert len(results)==15
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,
                         'svg.fonttype':'path','savefig.facecolor':'white'})
    names=[data['writer_names'][str(w)] for w in range(8)]
    styles={
        'base20k':('20k 基座','#26323d','--','o'),
        'base30k':('30k 基座','#838d98',':','s'),
        'old_pt_B':('旧 B · 35k','#9a63b8','-.','D'),
        'old_S1_3000':('旧 S1 · +3000','#78a78b',':','v'),
        'old_S2_2500':('旧 S2 · +2500','#2f7d55','--','^'),
        'old_H1_3000':('旧 H1 · +3000','#9caa68',':','P'),
        'old_H2_3000':('旧 H2 · +3000','#697a34','--','X')}
    for w,colors in [(3,['#a3cce5','#65a8d1','#2c80b5','#15587f']),
                     (6,['#f5b982','#ec934d','#d66b21','#a94710'])]:
        for step,color,marker in zip((250,500,750,1000),colors,('o','s','^','D')):
            styles[f'flux_w{w}_{step:04d}']=(f"{'宋' if w==3 else '怀'} FLUX · +{step}",color,'-',marker)
    fig,axes=plt.subplots(2,1,figsize=(15,11.5))
    fig.subplots_adjust(left=.08,right=.98,top=.87,bottom=.245,hspace=.44)
    fig.suptitle('8 位书家 × 15 个 checkpoint',fontsize=23,fontweight='bold',y=.975)
    fig.text(.5,.929,'同一 test200（200 张） · EMA · Heun 50 / CFG 1 · 固定逐图噪声',ha='center',color='#505d69',fontsize=12)
    fig.text(.5,.903,'蓝色：宋徽宗 FLUX 后训练   |   橙色：怀素 FLUX 后训练   |   虚线 / 点划线：基座与旧方案',ha='center',color='#505d69',fontsize=11)
    x=np.arange(8);handles={}
    draw=sorted(results,key=lambda r:(r['variant'].startswith('flux'),r['variant']))
    for ax,metric,direction,limits in zip(axes,['ssim','lpips'],['越高越好 ↑','越低越好 ↓'],[(.45,.62),(.34,.45)]):
        for r in draw:
            label,color,ls,marker=styles[r['variant']]
            group=r['by_writer'] if metric=='ssim' else r['lpips_by_writer']
            ys=[group[str(w)][metric] for w in range(8)]
            assert len(ys)==8 and np.isfinite(ys).all()
            strong=r['variant'] in ('flux_w6_0750','flux_w6_1000')
            width=2.35 if strong else 1.55
            alpha=.95 if r['variant'].startswith('flux') else .7
            line,=ax.plot(x,ys,label=label,color=color,ls=ls,marker=marker,
                          linewidth=width,markersize=5,alpha=alpha)
            handles[r['variant']]=line
        ax.set_xticks(x,names,fontsize=12)
        ax.set_xlim(-.18,7.18);ax.set_ylim(*limits)
        ax.set_ylabel('SSIM' if metric=='ssim' else 'LPIPS–VGG',fontsize=14,labelpad=12)
        ax.set_title(('SSIM' if metric=='ssim' else 'LPIPS–VGG')+'  '+direction,loc='left',fontsize=15,fontweight='bold',pad=15)
        ax.grid(axis='y',color='#dce1e6',linewidth=.7)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#a8b0b8')
        ax.tick_params(axis='both',length=0,pad=8)
        ax.set_axisbelow(True)
    axes[1].set_xlabel('书法家',fontsize=12,labelpad=10)
    best_ssim=max(results,key=lambda r:r['ssim']);best_lpips=min(results,key=lambda r:r['lpips'])
    axes[0].text(1,1.055,f"整体最高：{styles[best_ssim['variant']][0]}  {best_ssim['ssim']:.4f}",
                 transform=axes[0].transAxes,ha='right',color='#545f68',fontsize=10)
    axes[1].text(1,1.055,f"整体最低：{styles[best_lpips['variant']][0]}  {best_lpips['lpips']:.4f}",
                 transform=axes[1].transAxes,ha='right',color='#545f68',fontsize=10)
    order=['base20k','base30k']+[f'flux_w{w}_{s:04d}' for w in (3,6) for s in (250,500,750,1000)]+['old_pt_B','old_S1_3000','old_S2_2500','old_H1_3000','old_H2_3000']
    fig.legend([handles[k] for k in order],[styles[k][0] for k in order],
               loc='lower center',bbox_to_anchor=(.5,.055),ncol=5,frameon=False,
               columnspacing=1.8,handlelength=2.9,fontsize=10.5,labelspacing=1.1)
    fig.text(.5,.023,'每个点为该书家的逐图均值；整体数值按 200 张图平均。SSIM 对原二值 GT，LPIPS 使用 VGG v0.1。',ha='center',fontsize=10,color='#64707b')
    fig.savefig(ROOT/'all8_metrics.png',dpi=220)
    fig.savefig(ROOT/'all8_metrics.svg')
    plt.close(fig)
    print(ROOT/'all8_metrics.png')


if __name__=='__main__':main()
