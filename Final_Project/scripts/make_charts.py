import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.25,"grid.linewidth":.6})
BLUE,ORANGE,GREEN,GREY,INK="#2a6fb5","#d9692f","#2e9a6e","#8a8f98","#222"
# Fig: test macro-F1 with CI
m=["Small CNN, default","EfficientNet, default","EfficientNet, random search","EfficientNet, Bayesian (TPE)","EfficientNet, Hyperband"]
f=[.5463,.7591,.7735,.7756,.7760]; lo=[.5295,.7416,.7579,.7601,.7606]; hi=[.5611,.7739,.7864,.7891,.7904]
seeds=[[.5618,.5382,.5388],[.7526,.7605,.7642],[.7693,.7766,.7747],[.7866,.7805,.7598],[.7448,.7740,.8091]]
fig,ax=plt.subplots(figsize=(7.2,3.3)); y=np.arange(len(m))[::-1]
for i,(yy,ff,l,h,s) in enumerate(zip(y,f,lo,hi,seeds)):
    c=GREY if i==0 else (BLUE if i==1 else GREEN)
    ax.plot([l,h],[yy,yy],color=c,lw=2.2,solid_capstyle="round"); ax.plot(ff,yy,"o",color=c,ms=8,zorder=3)
    ax.plot(s,[yy-.22]*3,"|",color=INK,ms=7,alpha=.6)
    ax.text(h+.006,yy,f"{ff:.3f}",va="center",fontsize=9,color=INK)
ax.set_yticks(y,m); ax.set_xlim(.5,.84); ax.set_xlabel("Test macro-F1")
ax.grid(axis="y",visible=False); plt.tight_layout(); plt.savefig("fig_test.png",dpi=220); plt.close()
# Fig: search progress
x=[9,18,27,36,54,72]
R=[.6915,.6915,.6915,.6915,.7255,.7255]; B=[.6851,.6851,.6851,.6909,.7154,.7302]; H=[.6763,.6763,.6803,.7068,.7227,.7227]
fig,ax=plt.subplots(figsize=(6.4,3.4))
for d,c,ls,mk,lab in ((R,BLUE,"-","o","Random search"),(B,ORANGE,"--","s","Bayesian (TPE)"),(H,GREEN,"-.","^","Hyperband")):
    ax.step(x,d,where="post",color=c,ls=ls,lw=1.8); ax.plot(x,d,mk,color=c,ms=5,label=lab)
ax.set_xlabel("Training epochs spent by the search (budget = 72)"); ax.set_ylabel("Best validation macro-F1 so far\n(mean of 3 seeds)")
ax.set_xticks(x); ax.set_ylim(.665,.74); ax.set_xlim(6,75); ax.legend(frameon=False,loc="lower right"); plt.tight_layout(); plt.savefig("fig_search.png",dpi=220); plt.close()
# Fig: early stopping trade-off
pf=[(1,72.77,.7503),("2",59.55,.7645),("3",56.24,.7645),(5,5.53,.7955),(8,0,.7923)]
pl=[(1,72.77,.7503),("2",55.15,.7689),("3",51.84,.7689),(5,19.89,.7860),(8,11.04,.7860)]
fig,ax=plt.subplots(figsize=(6.8,3.6))
for d,c,mk,lab in ((pf,BLUE,"o","Monitor validation macro-F1"),(pl,ORANGE,"s","Monitor validation loss")):
    xs=[a[1] for a in d]; ys=[a[2] for a in d]; ax.plot(xs,ys,mk+"-",color=c,lw=1.6,ms=6,label=lab)
    for p,a,b in d:
        off={("2",BLUE):(4,-13),("3",BLUE):(-22,-13),("2",ORANGE):(4,6),("3",ORANGE):(-22,6),(1,BLUE):(-30,6),(1,ORANGE):(-30,-13)}.get((p,c),(5,6 if c==BLUE else -13))
        ax.annotate(f"p={p}",(a,b),xytext=off,textcoords="offset points",fontsize=8,color=c)
ax.axhline(.7923,color=GREY,ls=":",lw=1.2); ax.text(73,.7935,"No stopping (best of 30 epochs): 0.792",ha="right",fontsize=8,color=GREY)
ax.plot(66.15,.7591,"D",color=GREEN,ms=7); ax.annotate("Fixed 10 epochs: 0.759",(66.15,.7591),xytext=(-118,-4),textcoords="offset points",fontsize=8,color=GREEN)
ax.set_xlabel("Training time saved compared with 30 epochs (%)"); ax.set_ylabel("Test macro-F1 (mean of 3 seeds)")
ax.set_xlim(-3,78); ax.set_ylim(.74,.805); ax.legend(frameon=False,loc="lower left",fontsize=8.5); plt.tight_layout(); plt.savefig("fig_stopping.png",dpi=220); plt.close()
# Fig: per-class recall
cls=["Disturbed","Merging","Round smooth","In-between smooth","Cigar smooth","Barred spiral","Tight spiral","Loose spiral","Edge-on, no bulge","Edge-on, bulge"]
cnn=[.340,.716,.799,.563,.693,.632,.441,.210,.629,.733]; eff=[.549,.877,.915,.781,.720,.820,.707,.569,.923,.850]
tun=np.mean([[.536,.866,.936,.909,.860,.798,.759,.540,.950,.837],[.557,.860,.916,.793,.787,.873,.791,.546,.951,.846],[.534,.879,.922,.842,.760,.895,.619,.611,.875,.927]],0)
o=np.argsort(eff); fig,ax=plt.subplots(figsize=(7,4)); yy=np.arange(10)
for d,c,mk,lab in ((cnn,GREY,"o","Small CNN"),(eff,BLUE,"s","EfficientNet, default"),(tun,GREEN,"^","EfficientNet, tuned (mean of 3 methods)")):
    ax.plot(np.array(d)[o],yy,mk,color=c,ms=6.5,label=lab)
for i,j in enumerate(o): ax.plot([min(cnn[j],eff[j],tun[j]),max(cnn[j],eff[j],tun[j])],[i,i],color="#ccc",lw=1,zorder=0)
ax.set_yticks(yy,[cls[j] for j in o]); ax.set_xlabel("Test recall (share of each class found)"); ax.set_xlim(.15,1); ax.grid(axis="y",visible=False)
ax.legend(frameon=False,loc="upper left",fontsize=8.5); plt.tight_layout(); plt.savefig("fig_recall.png",dpi=220); plt.close()
print("ok")
