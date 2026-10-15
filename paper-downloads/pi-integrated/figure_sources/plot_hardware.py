"""Redraw two hardware figures at the final ACM single-column width.

Uses archived observations only. No simulator, training or QPU execution.
"""
from pathlib import Path
import json
from decimal import Decimal,ROUND_FLOOR,ROUND_CEILING
import numpy as np
import pandas as pd
import os,tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'qcert-paper-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
R=Path(__file__).resolve().parents[1];DATA=R/'figure_data';OUT=R/'figures'
BLACK='#222222';GRAY='#777777';BLUE='#0072B2';ORANGE='#E69F00'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.5,
 'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
 'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
def qfmt(value,upper=False):
 return str(Decimal(str(value)).quantize(Decimal('0.0001'),rounding=ROUND_CEILING if upper else ROUND_FLOOR))
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.04)
 fig.savefig(OUT/(name+'.png'),bbox_inches='tight',pad_inches=.04,dpi=180)
 plt.close(fig)
def hierarchy():
 d=pd.read_csv(DATA/'stage1_certificates.csv',float_precision='round_trip');report={}
 modes=[('Simulator',BLUE,'r_sim__pure_pairwise','correct',1,True),
 ('Anchor\naudit',ORANGE,'r_audit__pure_pairwise','correct',1,True),
 ('Online\nproduct\n(conditional)',BLACK,'r_online__pure_pairwise','correct_online',1,False),
 ('Online\ngeneral',BLACK,'r_online__pure_pairwise','correct_online',.5,True)]
 fig,axes=plt.subplots(1,2,figsize=(5.7,2.7),constrained_layout=True)
 for ax,task,title in zip(axes,['mnist_3v8','fashion_sn_ab'],['MNIST 3 vs 8','Fashion Sneaker vs Boot']):
  g=d[d.task==task];report[task]={}
  for i,(label,color,radius,correct,factor,filled) in enumerate(modes):
   v=np.array([(h[radius]*h[correct]).mean()*factor for _,h in g.groupby('seed')]);mean=float(np.mean(v))
   report[task][label.replace('\n',' ')]={'seed_acrs':v.tolist(),'mean_acr':mean}
   ax.scatter([i]*len(v),v,s=20,facecolor=color if filled else 'white',edgecolor=color,alpha=.65,zorder=2)
   ax.scatter(i,mean,s=44,marker='D',facecolor=color if filled else 'white',edgecolor=color,zorder=3)
  ax.set_xticks(range(4),[m[0] for m in modes]);ax.set(title=title,ylim=(0,None));ax.grid(axis='y',alpha=.17)
  ax.yaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
 axes[0].set_ylabel('Correctness-inclusive ACR')
 save(fig,'IBM_final_ACR_hierarchy');return report
def balls():
 d=pd.read_csv(DATA/'hardware_scalar_refinement_examples.csv',float_precision='round_trip');report=[]
 fig=plt.figure(figsize=(5.7,5.15));gs=fig.add_gridspec(2,3,width_ratios=[1,1.38,1.15],left=.09,right=.985,bottom=.21,top=.83,hspace=.95,wspace=.60)
 for i,r in enumerate(d.itertuples()):
  lo=float(r.old_lower);hi=float(r.upper);pad=float(r.old_margin_pad)
  a=fig.add_subplot(gs[i,0]);a.add_patch(Circle((0,0),2*lo,fill=False,ls=(0,(4,2)),edgecolor=BLACK,lw=1))
  a.add_patch(Circle((0,0),lo,facecolor='#DDDDDD',edgecolor=BLACK,lw=1.3));a.scatter(0,0,c=BLACK,s=12,zorder=3)
  a.axhline(0,c='#DDDDDD',lw=.5,zorder=0);a.axvline(0,c='#DDDDDD',lw=.5,zorder=0)
  a.set(xlim=(-.14,.14),ylim=(-.14,.14),xticks=[-.1,0,.1],yticks=[-.1,0,.1],xlabel=r'$\delta_\parallel$ (PCA)',ylabel=r'$\delta_\perp$ (PCA)');a.set_aspect('equal')
  b=fig.add_subplot(gs[i,1]);b.plot([lo,hi],[.5,.5],c='#AAAAAA',lw=5,solid_capstyle='butt')
  b.vlines([lo,hi],.41,.59,color=BLACK,lw=1)
  b.text(.51,.18,'Boundary unresolved',ha='center',fontsize=7.5)
  b.text(lo,1.14,f'R\n{qfmt(lo)}',ha='left',va='top',fontsize=7.5);b.text(hi,1.14,f'U\n{qfmt(hi,True)}',ha='right',va='top',fontsize=7.5)
  b.plot([0,lo],[-.1,-.1],c=BLACK,lw=3);b.plot([0,2*lo],[-.32,-.32],c=BLACK,ls='--',lw=1)
  b.scatter(hi,-.1,c=BLACK,marker='X',s=30);b.text(hi,-.55,'Confirmed attack',ha='right',fontsize=7.5)
  b.text(.5,-.89,f'U/R = {hi/lo:.1f}'+r'$\times$',ha='center',fontsize=8)
  b.set(xlim=(-.03,1.06),ylim=(-1.05,1.25),yticks=[],xticks=[0,.5,1],xlabel=r'PCA $\ell_2$ distance');b.spines['left'].set_visible(False)
  c=fig.add_subplot(gs[i,2]);margin=np.array([r.clean_normalized_margin,r.attack_normalized_margin])
  c.axvline(0,c=GRAY,ls='--',lw=.9);c.errorbar(margin,[1,0],xerr=pad,fmt='o',c=BLACK,ms=3,capsize=2,lw=1)
  for y,v in zip([1,0],margin):c.text(.5,y+.25,f'[{qfmt(v-pad)}, {qfmt(v+pad,True)}]',ha='center',fontsize=7.2,transform=c.get_yaxis_transform())
  c.set(xlim=(-.25,.7),ylim=(-.6,1.6),xticks=[0,.3,.6],yticks=[0,1],yticklabels=['Attack','Clean'],xlabel=r'Margin / $c_{yj}$')
  c.spines['left'].set_visible(False);c.tick_params(axis='y',length=0,pad=2)
  c.text(.5,-.42,f'{int(r.shots):,} shots/query',transform=c.transAxes,ha='center',fontsize=7.5)
  if i==0:
   for ax,title in zip([a,b,c],['(a) Certified ball','(b) Radius bracket','(c) Hardware margins']):
    pos=ax.get_position();fig.text((pos.x0+pos.x1)/2,.985,title,fontsize=8,ha='center')
  rowtitle=('MNIST 3 vs 8' if i==0 else 'Fashion Sneaker vs Boot')+f' | seed {r.seed}, point {r.point}'
  fig.text(.09,.905 if i==0 else .47,rowtitle,fontsize=8.5,weight='bold')
  report.append({'task':r.task,'lower_general':lo,'lower_product_conditional':2*lo,'upper_attack':hi,'clean_margin_interval':(margin[0]+np.array([-pad,pad])).tolist(),'attack_margin_interval':(margin[1]+np.array([-pad,pad])).tolist()})
 handles=[Line2D([0],[0],c=BLACK,lw=1.5,label='General-state bound'),Line2D([0],[0],c=BLACK,lw=1,ls='--',label='Product-state bound (conditional)'),Line2D([0],[0],c=BLACK,marker='X',ls='',ms=4,label='Confirmed endpoint')]
 fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=2,frameon=False,fontsize=7.5)
 save(fig,'hardware_balls_and_confirmed_attacks');return report
if __name__=='__main__':
 report={'hierarchy':hierarchy(),'balls':balls()}
 (R/'verification/redrawn_figure_values.json').write_text(json.dumps(report,indent=2))
