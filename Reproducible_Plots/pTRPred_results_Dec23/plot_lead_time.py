"""Plot and audit first-alert lead time to configurable temperature landmarks.
Source: historical, already-smoothed Temperature score exports; no detector refit.
"""
import argparse
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent

def first_index(values, threshold):
    hits = np.flatnonzero(np.isfinite(values) & (values >= threshold))
    return int(hits[0]) if hits.size else np.nan

def load_exports(results, labels, significance, degrees, dt):
    labels = pd.read_csv(labels)
    if not labels.dataset_name.is_unique or not labels.label.isin([0, 1, 2]).all():
        raise ValueError('Expected unique dataset_name and expert labels 0/1/2.')
    records = []
    with zipfile.ZipFile(results) as z:
        for file in z.namelist():
            if not file.startswith('T_result/') or not file.endswith('.csv'):
                continue
            name = Path(file).name.split('.xlsx_reform_')[0]
            d = pd.read_csv(z.open(file))
            if not np.array_equal(d['Unnamed: 0'].to_numpy(), np.arange(1, len(d)+1)):
                raise ValueError(f'Nonconsecutive exported row indices: {name}')
            score, temp = d.detected_value_rt.to_numpy(float), d.temperature.to_numpy(float)
            hit = first_index(score, significance)
            r = dict(dataset_name=name, source_file=file, export_rows=len(d),
                     max_temperature_in_export_C=np.nanmax(temp), max_score=np.nanmax(score),
                     first_detection_index0=hit, significance=significance,
                     trigger_temperature_C=temp[int(hit)] if np.isfinite(hit) else np.nan,
                     trigger_score=score[int(hit)] if np.isfinite(hit) else np.nan)
            for degree in degrees:
                ref = first_index(temp, degree)
                records.append(dict(r, reference_C=degree, reference_index0=ref,
                                    lead_time_s=round((ref-hit)*dt, 10)))
    df = pd.DataFrame(records).merge(labels, on='dataset_name', how='outer',
                                     validate='many_to_one', indicator=True)
    if not df._merge.eq('both').all():
        raise ValueError('Export and expert-label test identifiers do not match.')
    df = df.drop(columns='_merge')
    if df.duplicated(['dataset_name','reference_C']).any():
        raise ValueError('Duplicate detector export per test.')
    if not (df.groupby('reference_C').size() == len(labels)).all():
        raise ValueError('Each landmark must include every expert-labelled record.')
    df['reference_observed'] = df.reference_index0.notna()
    df['full_record_reached_reference'] = df.max_temperature_C.ge(df.reference_C)
    if (df.reference_observed & ~df.full_record_reached_reference).any():
        raise ValueError('An exported reference conflicts with full-record maximum temperature.')
    df['pre_reference_detected'] = df.lead_time_s.gt(0)
    df['lead_status'] = np.select(
        [~df.reference_observed & df.full_record_reached_reference,
         ~df.reference_observed, df.first_detection_index0.isna(),
         df.lead_time_s.gt(0)],
        ['reference_outside_export','reference_not_reached','no_threshold_crossing','early'],
        default='at_or_after_reference')
    return df

def plot_histogram(x, destination, annotate, cohort_n, outside_n):
    fig, ax = plt.subplots(figsize=(10,6),facecolor='white')
    right = max(100, int(np.ceil(x.max()/10))*10) if len(x) else 100
    bins = np.arange(0,right+1,10)
    assert np.histogram(x,bins=bins)[0].sum() == len(x)
    ax.hist(x,bins=bins,color='darkblue',edgecolor='white',linewidth=1.2,alpha=.85,zorder=3)
    if len(x):
        ax.axvline(x.mean(),color='#d62728',linestyle='--',linewidth=2.25,
                   label=f'Mean: {x.mean():.1f}s',zorder=4)
        ax.axvline(x.median(),color='#F5A623',linestyle='-',linewidth=2.25,
                   label=f'Median: {x.median():.1f}s',zorder=4)
        ax.legend(loc='upper right',fontsize=18)
    else:
        ax.text(.5,.5,'No pre-reference threshold crossings',transform=ax.transAxes,
                ha='center',va='center',fontsize=14)
    ax.set_xlabel('Lead Time (s)',labelpad=10,fontsize=16)
    ax.set_ylabel('Number of Cells',labelpad=10,fontsize=16)
    ax.set_xlim(0,right);ax.set_xticks(bins)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    for s in ['top','right']:ax.spines[s].set_visible(False)
    if annotate:
        ax.text(.98,.72,f'{len(x)} of {cohort_n} observed-reference tests detected early\n'
                f'{outside_n} additional positive references outside export',
                transform=ax.transAxes,ha='right',va='top',fontsize=12,color='#343434')
    ax.grid(False);plt.tight_layout()
    fig.savefig(destination.with_suffix('.pdf'),facecolor='white')
    fig.savefig(destination.with_suffix('.png'),dpi=250,facecolor='white')
    plt.close(fig)

def metrics(g):
    pos = g[g.label.eq(1)]
    b = pos[pos.reference_observed]
    x = b.loc[b.pre_reference_detected,'lead_time_s']
    return dict(n_tests=len(g),n_definitive=int(g.label.isin([0,1]).sum()),
                n_positive=len(pos),all_reference_observed=int(g.reference_observed.sum()),
                all_full_record_reached=int(g.full_record_reached_reference.sum()),
                positive_full_record_reached=int(pos.full_record_reached_reference.sum()),
                positive_reference_observed=len(b),
                positive_reference_outside_export=int(pos.lead_status.eq('reference_outside_export').sum()),
                positive_reference_not_reached=int(pos.lead_status.eq('reference_not_reached').sum()),
                early_detections=len(x),
                at_or_after_reference=int(b.lead_status.eq('at_or_after_reference').sum()),
                no_threshold_crossing=int(b.lead_status.eq('no_threshold_crossing').sum()),
                early_fraction_observed_reference=len(x)/len(b) if len(b) else np.nan,
                mean_lead_s=x.mean(),median_lead_s=x.median())

#Aligned with the results.
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'inputs/T_result.zip')
    p.add_argument('--labels',type=Path,default=ROOT/'inputs/expert_labels.csv')
    p.add_argument('--out',type=Path,default=ROOT/'outputs/lead')
    p.add_argument('--degree','--reference-temperature',dest='degrees',type=float,nargs='+',default=[50,60,70])
    p.add_argument('--significance','--threshold',dest='significance',type=float,default=.3,
                   help='Score threshold c, inclusive: score >= c. Not a p-value.')
    p.add_argument('--dt',type=float,default=.1,help='Seconds per recorded index (default 0.1).')
    p.add_argument('--annotate-counts',action='store_true')
    args=p.parse_args()
    if not 0 < args.significance <= 1 or not np.isfinite(args.dt) or args.dt<=0 or not all(np.isfinite(args.degrees)):
        p.error('Require 0 < significance <= 1, positive dt, finite temperatures.')
    degrees=sorted(set(args.degrees))
    args.out.mkdir(parents=True,exist_ok=True)
    df=load_exports(args.results,args.labels,args.significance,degrees,args.dt)
    rows=[];severity=[]
    for degree,g in df.groupby('reference_C',sort=True):
        m=metrics(g);rows.append(dict(reference_C=degree,significance=args.significance,**m))
        assert m['early_detections']+m['at_or_after_reference']+m['no_threshold_crossing']==m['positive_reference_observed']
        assert m['positive_reference_observed']+m['positive_reference_outside_export']==m['positive_full_record_reached']
        assert m['positive_full_record_reached']+m['positive_reference_not_reached']==m['n_positive']
        for s,sub in g.groupby('severity'):
            severity.append(dict(reference_C=degree,significance=args.significance,severity=s,**metrics(sub)))
        b=g[(g.label==1)&g.reference_observed].copy()
        x=b.loc[b.pre_reference_detected,'lead_time_s']
        tag=f'{degree:g}'.replace('.','p')
        c=f'{args.significance:g}'.replace('.','p')
        g.to_csv(args.out/f'T_Lead{tag}_c{c}_AllTests.csv',index=False,float_format='%.12g')
        b.to_csv(args.out/f'T_Lead{tag}_c{c}_PositiveCohort.csv',index=False,float_format='%.12g')
        plot_histogram(x,args.out/f'pTRPred_Figure5_T_Lead{tag}_c{c}',
                       args.annotate_counts,len(b),m['positive_reference_outside_export'])
    summary=pd.DataFrame(rows)
    assert summary.positive_reference_observed.is_monotonic_decreasing
    summary.to_csv(args.out/'reference_summary.csv',index=False,float_format='%.12g')
    pd.DataFrame(severity).to_csv(args.out/'reference_by_severity.csv',index=False,float_format='%.12g')
    print(summary.to_string(index=False))

if __name__=='__main__': main()
