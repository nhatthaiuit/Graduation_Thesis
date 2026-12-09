from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
P = ROOT / "thesis_pipeline"
R = P / "results"
OUT = ROOT
SEEDS = [42, 52, 62, 72, 82]
METRICS = ["rmse_log", "mae_log", "r2_log", "rmse_vnd", "mae_vnd", "r2_vnd", "mdape_pct"]
LOWER_BETTER = {"rmse_log", "mae_log", "rmse_vnd", "mae_vnd", "mdape_pct"}

def metric(y, pred):
    e = pred-y
    v = np.exp(y)
    vp = np.exp(pred)
    return {"rmse_log":np.sqrt(np.mean(e**2)),
            "mae_log":np.mean(np.abs(e)),
            "r2_log":1-np.sum(e**2)/np.sum((y-y.mean())**2),
            "rmse_vnd":np.sqrt(np.mean((vp-v)**2)),
            "mae_vnd":np.mean(np.abs(vp-v)),
            "r2_vnd":1-np.sum((vp-v)**2)/np.sum((v-v.mean())**2),
            "mdape_pct":100*np.median(np.abs(vp-v)/v)}

def main():
    paired = pd.read_csv(R/"h1_matched/random/paired_metrics.csv")
    seeds = pd.DataFrame({"seed":paired.seed.astype(int)})
    for m in METRICS:
        seeds[f"{m}_no_text"] = paired[f"{m}_without_text"]
        seeds[f"{m}_text"] = paired[f"{m}_with_text"]
        seeds[f"{m}_difference_text_minus_no_text"] = seeds[f"{m}_text"]-seeds[f"{m}_no_text"]
        seeds[f"{m}_relative_change_pct"] = 100*seeds[f"{m}_difference_text_minus_no_text"]/seeds[f"{m}_no_text"]
    seeds.to_csv(OUT/"SEED_LEVEL_COMPARISON.csv",index=False)

    tests=[]
    for m in METRICS:
        a=seeds[f"{m}_no_text"].to_numpy()
        b=seeds[f"{m}_text"].to_numpy()
        d=b-a
        better = -d if m in LOWER_BETTER else d
        # Exact two-sided sign-flip randomization over all 2^5 sign assignments.
        observed=abs(d.mean())
        vals=[]
        for mask in range(1<<len(d)):
            signs=np.array([1 if mask & (1<<i) else -1 for i in range(len(d))])
            vals.append(abs(np.mean(d*signs)))
        perm_p=np.mean(np.asarray(vals)>=observed-1e-15)
        try:
            wil=stats.wilcoxon(d,zero_method="wilcox",alternative="two-sided",method="exact")
            wp=float(wil.pvalue)
        except ValueError: wp=np.nan
        tt=stats.ttest_rel(b,a)
        n=len(d); sd=d.std(ddof=1); sem=sd/np.sqrt(n)
        tcrit=stats.t.ppf(.975,n-1)
        # Hedges-corrected paired standardized difference (dz).
        dz=float(d.mean()/sd) if sd else np.nan
        correction=1-3/(4*n-5) if n>2 else np.nan
        tests.append({"metric":m,"n_seed_pairs":n,"mean_no_text":a.mean(),"sd_no_text":a.std(ddof=1),"median_no_text":np.median(a),"min_no_text":a.min(),"max_no_text":a.max(),
                      "mean_text":b.mean(),"sd_text":b.std(ddof=1),"median_text":np.median(b),"min_text":b.min(),"max_text":b.max(),
                      "mean_paired_difference_text_minus_no_text":d.mean(),"sd_paired_difference":sd,
                      "relative_change_pct_of_no_text":100*d.mean()/a.mean(),
                      "mean_improvement_positive_pct":100*better.mean()/a.mean(),
                      "seed_variability_ci95_low":d.mean()-tcrit*sem,"seed_variability_ci95_high":d.mean()+tcrit*sem,
                      "paired_t_p_descriptive":float(tt.pvalue),"wilcoxon_exact_p_descriptive":wp,
                      "exact_sign_flip_p_descriptive":perm_p,"paired_standardized_dz":dz,"paired_hedges_gz":dz*correction})
    tests_df=pd.DataFrame(tests)
    tests_df.to_csv(OUT/"STATISTICAL_TESTS.csv",index=False)

    # Rebuild paired listing-level measures from saved predictions. Resample text groups
    # as clusters, and average per-seed metric differences within each sampled dataset.
    manifest=pd.read_csv(ROOT/"kan_hanoi/results/random/splits.csv",dtype={"id":str})
    test=manifest.loc[manifest.split.eq("test")].set_index("id")
    ids=test.index
    group=test.group.to_numpy()
    unique, inverse=np.unique(group,return_inverse=True)
    rng=np.random.default_rng(20261203)
    B=10000
    sampled=rng.integers(0,len(unique),size=(B,len(unique)))
    boot={}
    point={}
    for m in ["rmse_log","mae_log","rmse_vnd"]:
        per_seed=[]
        for seed in SEEDS:
            p0=R/f"h1_matched/random/predictions_seed_{seed}.csv"
            p1=R/f"text_models/random/kan_phobert_full/predictions_seed_{seed}.csv"
            a=pd.read_csv(p0,dtype={"id":str}).set_index("id").loc[ids]
            b=pd.read_csv(p1,dtype={"id":str}).set_index("id").loc[ids]
            if not np.array_equal(a.actual_log_price.to_numpy(),b.actual_log_price.to_numpy()):
                raise ValueError(f"Target mismatch seed {seed}")
            y=a.actual_log_price.to_numpy()
            pa=a.predicted_log_price.to_numpy(); pb=b.predicted_log_price.to_numpy()
            def per_group(metric_values):
                return np.bincount(inverse,weights=metric_values,minlength=len(unique))
            if m=="rmse_log":
                aa=per_group((pa-y)**2); bb=per_group((pb-y)**2)
                na=np.bincount(inverse); # equal cluster resampling, aggregate row-level squared error
                # Resample clusters, retaining all rows per sampled group.
                numer_a=aa[sampled].sum(axis=1); numer_b=bb[sampled].sum(axis=1)
                denom=na[sampled].sum(axis=1)
                dif=np.sqrt(numer_b/denom)-np.sqrt(numer_a/denom)
                point_seed=np.sqrt(np.mean((pb-y)**2))-np.sqrt(np.mean((pa-y)**2))
            elif m=="mae_log":
                aa=per_group(np.abs(pa-y));bb=per_group(np.abs(pb-y));na=np.bincount(inverse)
                dif=(bb[sampled].sum(axis=1)-aa[sampled].sum(axis=1))/na[sampled].sum(axis=1)
                point_seed=np.mean(np.abs(pb-y))-np.mean(np.abs(pa-y))
            elif m=="rmse_vnd":
                va=np.exp(y);vpa=np.exp(pa);vpb=np.exp(pb);na=np.bincount(inverse)
                aa=per_group((vpa-va)**2);bb=per_group((vpb-va)**2)
                dif=np.sqrt(bb[sampled].sum(axis=1)/na[sampled].sum(axis=1))-np.sqrt(aa[sampled].sum(axis=1)/na[sampled].sum(axis=1))
                point_seed=np.sqrt(np.mean((vpb-va)**2))-np.sqrt(np.mean((vpa-va)**2))
            else:
                # Cluster bootstrap of listing-level absolute percentage errors.
                va=np.exp(y);vpa=np.exp(pa);vpb=np.exp(pb);na=np.bincount(inverse)
                ea=per_group(np.abs(vpa-va)/va);eb=per_group(np.abs(vpb-va)/va)
                # Use cluster resamples and pooled observations, then median.
                # Flatten sampled cluster observations, preserving all listings in selected clusters.
                dif=[]
                for take in sampled:
                    aa=[];bb=[]
                    for g in take:
                        mask=inverse==g
                        aa.extend((np.abs(vpa-va)/va)[mask]);bb.extend((np.abs(vpb-va)/va)[mask])
                    dif.append(100*(np.median(bb)-np.median(aa)))
                dif=np.asarray(dif)
                point_seed=100*(np.median(np.abs(vpb-va)/va)-np.median(np.abs(vpa-va)/va))
            per_seed.append((point_seed,dif))
        # Bootstrap average across the five paired seeds, keeping same sampled clusters.
        point[m]=np.mean([v[0] for v in per_seed])
        boot[m]=np.mean(np.stack([v[1] for v in per_seed]),axis=0)
    boot_rows=[]
    for m,v in boot.items():
        boot_rows.append({"metric":m,"estimand":"mean over fixed 5 seeds; paired test-set listing-group bootstrap",
                          "mean_difference_text_minus_no_text":point[m],"cluster_bootstrap_ci95_low":np.quantile(v,.025),
                          "cluster_bootstrap_ci95_high":np.quantile(v,.975),"test_groups":len(unique),
                          "test_listings":len(ids),"replicates":B,"seed_variability_included":False})
    pd.DataFrame(boot_rows).to_csv(OUT/"PREDICTION_CLUSTER_BOOTSTRAP.csv",index=False)

    # Publication-ready descriptive tables and figures.
    summary=[]
    for m in METRICS:
        r=tests_df.set_index("metric").loc[m]
        summary.append({"Metric":m,"No text mean (SD)":f"{r.mean_no_text:.4g} ({r.sd_no_text:.3g})",
                        "Text mean (SD)":f"{r.mean_text:.4g} ({r.sd_text:.3g})",
                        "Paired difference":f"{r.mean_paired_difference_text_minus_no_text:.4g}",
                        "Relative change (%)":f"{r.relative_change_pct_of_no_text:.2f}"})
    pd.DataFrame(summary).to_csv(OUT/"PUBLICATION_TABLE_H1.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4.8))
    x=np.arange(len(SEEDS)); width=.36
    ax.bar(x-width/2,seeds.rmse_log_no_text,width,label="No listing text",color="#8296ad")
    ax.bar(x+width/2,seeds.rmse_log_text,width,label="Masked listing text",color="#146b70")
    ax.set_xticks(x,[str(s) for s in SEEDS]);ax.set_xlabel("Training seed")
    ax.set_ylabel("Test RMSE on log asking price");ax.set_title("H1 matched comparison across training seeds")
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False);fig.tight_layout()
    fig.savefig(OUT/"H1_RMSE_BY_SEED.png",dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.8))
    d=seeds.rmse_log_difference_text_minus_no_text
    ax.axhline(0,color="#777777",lw=1);ax.plot(x,d,marker="o",lw=1.8,color="#146b70")
    for i,v in enumerate(d):ax.annotate(f"{v:+.4f}",(i,v),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
    ax.set_xticks(x,[str(s) for s in SEEDS]);ax.set_xlabel("Training seed")
    ax.set_ylabel("Paired difference in test log RMSE\n(text minus no text)")
    ax.set_title("H1 paired change by training seed");ax.spines[['top','right']].set_visible(False);fig.tight_layout()
    fig.savefig(OUT/"H1_PAIRED_DIFFERENCE.png",dpi=220);plt.close(fig)

    r=tests_df.set_index("metric").loc["rmse_log"]
    br=pd.read_csv(OUT/"PREDICTION_CLUSTER_BOOTSTRAP.csv").set_index("metric").loc["rmse_log"]
    para=(f"In the matched frozen-PhoBERT ablation, adding the listing-specific masked text reduced test log-RMSE in all five training seeds. "
          f"The mean paired difference (text minus zero-vector control) was {r.mean_paired_difference_text_minus_no_text:.4f} "
          f"(SD across seeds {r.sd_paired_difference:.4f}; relative change {r.relative_change_pct_of_no_text:.2f}%). "
          f"The listing-group paired bootstrap interval, conditional on these five fitted seed pairs and the fixed test sample, was "
          f"[{br.cluster_bootstrap_ci95_low:.4f}, {br.cluster_bootstrap_ci95_high:.4f}]. "
          f"The five seeds share one test set and therefore quantify training variability, not five independent datasets. "
          f"The bootstrap quantifies test-sample uncertainty conditional on the fitted models and does not include retraining variability. "
          f"Accordingly, these results indicate an observed and seed-consistent improvement for log-scale prediction in this sample; "
          f"they do not establish a causal semantic contribution of text or a universal performance gain.")
    (OUT/"ACADEMIC_ENGLISH_INTERPRETATION.md").write_text(para+"\n",encoding="utf-8")
    print("seed rows",len(seeds),"bootstrap groups",len(unique),"metrics",len(tests_df))
    print(tests_df[["metric","mean_paired_difference_text_minus_no_text","relative_change_pct_of_no_text","paired_t_p_descriptive","wilcoxon_exact_p_descriptive","exact_sign_flip_p_descriptive"]].to_string(index=False))
    print(para)

if __name__=="__main__": main()
