import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import lsm_core as lc
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial.distance import pdist
d0=pd.read_csv(os.path.join(lc.DEFAULT_PATHS['pkg'],'modelling_table_qc119.csv')); o=pd.read_csv('oof_primary.csv')
d0['dist_road_log1p']=np.log1p(d0.dist_road_m)
xy=d0[['x_utm','y_utm']].values; D=pdist(xy)
edges=np.arange(0,8001,400); mid=(edges[:-1]+edges[1:])/2
def vg(v):
    v=(v-v.mean())/v.std(); G=0.5*pdist(v[:,None],'sqeuclidean')
    g=np.array([G[(D>=a)&(D<b)].mean() for a,b in zip(edges[:-1],edges[1:])]); n=np.array([((D>=a)&(D<b)).sum() for a,b in zip(edges[:-1],edges[1:])])
    return g,n
def sph(h,c0,c,a): return np.where(h<a, c0+c*(1.5*h/a-0.5*(h/a)**3), c0+c)
def expo(h,c0,c,a): return c0+c*(1-np.exp(-3*h/a))
cols=['elevation_m','slope_deg','curvature','spi_ln','twi_ln','ndvi','precip_mm','drainage_density_km_km2','dist_river_m','dist_road_log1p','aspect_sin','aspect_cos']
res=[]
p=o.set_index('point_id').loc[d0.point_id,'p_GPC'].values
series={c:d0[c].values for c in cols}; series['OOF residual GPC']=d0.label.values-p
series['label']=d0.label.values.astype(float)
for c,v in series.items():
    g,n=vg(v.astype(float)); ok=n>=30
    try:
        pe,_=curve_fit(expo,mid[ok],g[ok],p0=[0.2,0.8,1500],bounds=([0,0,100],[2,3,20000]),sigma=1/np.sqrt(n[ok]))
        ps,_=curve_fit(sph,mid[ok],g[ok],p0=[0.2,0.8,1500],bounds=([0,0,100],[2,3,20000]),sigma=1/np.sqrt(n[ok]))
    except Exception as e: pe=ps=[np.nan]*3
    res.append(dict(var=c,exp_range_m=pe[2],exp_nugget_share=pe[0]/(pe[0]+pe[1]),sph_range_m=ps[2],sph_nug=ps[0]/(ps[0]+ps[1])))
R=pd.DataFrame(res); print(R.round(2).to_string()); 
P=R[~R['var'].isin(['OOF residual GPC','label'])]
print('median exp range predictors',P.exp_range_m.median(),'median sph',P.sph_range_m.median(), 'n<2000 sph',(P.sph_range_m<2000).sum(),'of',len(P))
print('pairs per bin',vg(series['label'])[1])
