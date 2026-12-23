"""Evaluate the existing full causal slope-voting window/threshold grid.

Per-cell score maxima are sufficient for this confusion-matrix evaluation.
No model training or time-series recomputation is performed here.
"""
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ['T','SVD','PCA','KPCA','ARIMA','ARIMAX']
COUNTS = ['TP','FP','TN','FN']
SCOPES = ['All','Soteria','NoSoteria']

def ratio(n,d):
    return n/d if d else np.full(np.shape(n),np.nan)

def read_inputs(args):
    cfg = pd.read_csv(args.settings)
    cells = pd.read_csv(args.cells)
    if not cfg.config_id.is_unique or not cells.dataset_name.is_unique:
        raise ValueError('Duplicate config_id or dataset_name.')
    if not cells.label.isin([0,1,2]).all() or cells[['label','group','severity','max_temperature_C']].isna().any().any():
        raise ValueError('Invalid or missing expert metadata.')
    with np.load(args.peaks,allow_pickle=False) as z:
        full,peak = z['full'],z['peak_window']
        if not np.array_equal(z['config_id'],cfg.config_id) or not np.array_equal(z['dataset_name'],cells.dataset_name):
            raise ValueError('Cache axis identifiers must match configuration and cell CSV order exactly.')
    if full.shape!=peak.shape or full.shape!=(len(cfg),len(cells)):
        raise ValueError('Incorrect cache dimensions.')
    for a in (full,peak):
        finite=a[np.isfinite(a)]
        if np.isinf(a).any() or np.any((finite<0)|(finite>1)):
            raise ValueError('Scores must be NaN or within [0,1].')
    if np.any(np.isfinite(peak)&(~np.isfinite(full)|(peak>full+1e-12))):
        raise ValueError('A peak-window score cannot exceed the corresponding full-record score.')
    return cfg,cells,full,peak

def partitions(cells):
    group=cells.group.to_numpy();severity=cells.severity.to_numpy()
    return [('overall','All',np.ones(len(cells),bool)),
            ('category','Soteria',group=='Soteria'),
            ('category','NoSoteria',group!='Soteria')]+[
            ('cell_group',g,group==g) for g in sorted(set(group))]+[
            ('severity',str(s),severity==s) for s in sorted(set(severity))]+[
            ('severity_Soteria',str(s),(severity==s)&(group=='Soteria')) for s in sorted(set(severity))]+[
            ('severity_NoSoteria',str(s),(severity==s)&(group!='Soteria')) for s in sorted(set(severity))]

def evaluate(cfg,cells,full,peak,args):
    label=cells.label.to_numpy();pos=label==1;neg=label==0;unknown=label==2
    low=pos&(cells.max_temperature_C.to_numpy()<60)
    thresholds=np.asarray(sorted(set(args.thresholds)),float)
    masks=partitions(cells)
    source_map={'T':['Temperature'],'SVD':[f'SVD {w}' for w in args.feature_windows],
                'PCA':[f'SVD {w}' for w in args.feature_windows],
                'KPCA':[f'KPCA {w}' for w in args.feature_windows],
                'ARIMA':['ARIMA'],'ARIMAX':['ARIMAX']}
    result=[]
    for method in args.methods:
        configs=cfg[cfg.signal.isin(source_map[method])]
        if args.lowers is not None: configs=configs[configs.lower.isin(args.lowers)]
        if args.uppers is not None: configs=configs[configs.upper.isin(args.uppers)]
        if args.h is not None: configs=configs[configs.h.isin(args.h)]
        if configs.empty:
            raise ValueError(f'No cached settings for {method} and requested grid.')
        for i,row in configs.iterrows():
            fa=full[i][None,:]>=thresholds[:,None]
            pa=peak[i][None,:]>=thresholds[:,None]
            if args.protocol=='peak1000_low60':
                tp=pos&np.where(low,fa,pa)
            elif args.protocol=='strict_peak1000':
                tp=pos&pa
            else:
                tp=pos&fa
            fp=neg&fa;tn=neg&~fa;fn=pos&~tp
            extra=tp&~pa&low
            for scope,stratum,mask in masks:
                npos=int((pos&mask).sum());nneg=int((neg&mask).sum());nu=int((unknown&mask).sum())
                n=npos+nneg
                T=tp[:,mask].sum(1); F=fp[:,mask].sum(1)
                N=tn[:,mask].sum(1); M=fn[:,mask].sum(1)
                result.append(pd.DataFrame(dict(
                    method=method,source_signal=row.signal,
                    feature_window=int(row.signal.split()[-1]) if row.signal.startswith(('SVD ','KPCA ')) else np.nan,
                    alias_of='SVD' if method=='PCA' else '',
                    config_id=row.config_id,window_size_lower=row.lower,window_size_higher=row.upper,
                    h=row.h,threshold=thresholds,protocol=args.protocol,scope=scope,stratum=stratum,
                    n_total=n+nu,n=n,n_positive=npos,n_negative=nneg,n_undecided=nu,
                    TP=T,FP=F,TN=N,FN=M,accuracy=ratio(T+N,n),sensitivity=ratio(T,npos),
                    specificity=ratio(N,nneg),FPR=ratio(F,nneg),prevalence=npos/n if n else np.nan,
                    precision=np.divide(T,T+F,out=np.full(T.shape,np.nan),where=(T+F)>0),
                    TP_in_peak_window=(pa&tp)[:,mask].sum(1),
                    TP_low60_outside_peak_window=extra[:,mask].sum(1))))
    out=pd.concat(result,ignore_index=True)
    assert (out.TP+out.FN==out.n_positive).all()
    assert (out.TN+out.FP==out.n_negative).all()
    keys=['method','config_id','threshold']
    all_=out[out.scope=='overall'].set_index(keys).sort_index()
    for scope in ['category','cell_group','severity']:
        sums=out[out.scope==scope].groupby(keys)[COUNTS+['n','n_total','n_undecided']].sum().sort_index()
        np.testing.assert_array_equal(all_[sums.columns],sums)
    for scope,base in [('severity_Soteria','Soteria'),('severity_NoSoteria','NoSoteria')]:
        ref=out[(out.scope=='category')&(out.stratum==base)].set_index(keys).sort_index()
        sums=out[out.scope==scope].groupby(keys)[COUNTS+['n','n_total','n_undecided']].sum().sort_index()
        np.testing.assert_array_equal(ref[sums.columns],sums)
    return out

def save_outputs(g,outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        g.to_csv(outdir/'Sensitivity_All_Strata.csv.gz',index=False,compression='gzip',float_format='%.12g')
        primary=g[g.scope.isin(['overall','category'])]
        primary.to_csv(outdir/'Sensitivity_Overall_Soteria_NoSoteria.csv',index=False,float_format='%.12g')
        for (method,lo,hi,scope),d in primary.groupby(['method','window_size_lower','window_size_higher','stratum']):
            folder=outdir/method
            folder.mkdir(exist_ok=True)
            d.sort_values(['feature_window','h','threshold']).to_csv(
                folder/f'{lo}_{hi}Perf_DF_Category_{scope}.csv',index=False,float_format='%.12g')
        # All tied best points are retained. This is in-sample tuning, not independent validation.
        for suffix,b in [('all_h',primary),('h30',primary[primary.h==30])]:
            if b.empty: continue
            b=b[b.n>0].copy()
            best=b.groupby(['method','source_signal','stratum']).accuracy.transform('max')
            b[np.isclose(b.accuracy,best,rtol=0,atol=1e-14)].sort_values(
                ['method','source_signal','stratum','TP','FP','threshold'],
                ascending=[True,True,True,False,True,False]).to_csv(
                outdir/f'Best_Settings_{suffix}_All_Ties.csv',index=False,float_format='%.12g')
    print(f'{g.method.nunique()} requested methods; {len(primary)//3} method/config/threshold evaluations; {len(g)} stratified rows.')
    print('All subgroup and severity totals reconcile with full-sample counts.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings',type=Path,default=ROOT/'inputs/grid_settings.csv')
    p.add_argument('--cells',type=Path,default=ROOT/'inputs/grid_cells.csv')
    p.add_argument('--peaks',type=Path,default=ROOT/'inputs/grid_score_peaks.npz')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/sensitivity')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    p.add_argument('--feature-windows',type=int,nargs='+',choices=[50,200],default=[200,50],
                   help='SVD/PCA/KPCA feature window; 200 is the manuscript primary setting.')
    p.add_argument('--lowers',type=int,nargs='+')
    p.add_argument('--uppers',type=int,nargs='+')
    p.add_argument('--h','--ma',dest='h',type=int,nargs='+',help='Keep only these cached smoothing windows (15,30,60).')
    p.add_argument('--thresholds',type=float,nargs='+',default=(np.arange(1,21)/20).tolist())
    p.add_argument('--protocol',choices=['peak1000_low60','strict_peak1000','full_record'],
                   default='peak1000_low60')
    args=p.parse_args()
    if len(set(args.methods))!=len(args.methods) or not all(np.isfinite(c) and 0<c<=1 for c in args.thresholds):
        p.error('Methods must be unique and thresholds in (0,1].')
    args.feature_windows=sorted(set(args.feature_windows))
    cfg,cells,full,peak=read_inputs(args)
    for name,values in [('lowers',args.lowers),('uppers',args.uppers),('h',args.h)]:
        field={'lowers':'lower','uppers':'upper','h':'h'}[name]
        if values is not None and not set(values).issubset(set(cfg[field])):
            p.error(f'Uncached {name} setting; available {sorted(cfg[field].unique())}')
    g=evaluate(cfg,cells,full,peak,args)
    save_outputs(g,args.out)

if __name__=='__main__':main()
