from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
P=ROOT/"thesis_pipeline"; R=P/"results"; O=ROOT/"ERROR_ANALYSIS_OUTPUT"; O.mkdir(exist_ok=True)
SEEDS=[42,52,62,72,82]
def load_predictions(scenario,model,seeds):
 folder=R/("text_models" if model=="kan_phobert_finetuned_full" else "baselines")/scenario/model
 frames=[]
 for seed in seeds:
  d=pd.read_csv(folder/f"predictions_seed_{seed}.csv",dtype={"id":str});d["seed"]=seed;frames.append(d)
 return pd.concat(frames,ignore_index=True)
def metrics(g):
 y=g.actual_log_price.to_numpy();p=g.predicted_log_price.to_numpy()
 a=np.exp(y);b=np.exp(p);e=p-y;ve=b-a
 return pd.Series({"n":len(g),"rmse_log":np.sqrt(np.mean(e**2)),"mae_log":np.mean(abs(e)),
 "rmse_vnd":np.sqrt(np.mean(ve**2)),"mae_vnd":np.mean(abs(ve)),
 "mdape_pct":100*np.median(abs(ve)/a),"mean_signed_log_error":np.mean(e),
 "mean_signed_vnd_error":np.mean(ve),"overprediction_rate":np.mean(ve>0)})
def main():
 data=pd.read_csv(ROOT/"Hanoi_Clean_Tabular (1).csv",dtype={"id":str})
 text=pd.read_csv(ROOT/"Hanoi_Clean_Text.csv",dtype={"id":str},usecols=["id","text_full_masked"])
 text["description_chars"]=text.text_full_masked.fillna("").str.len()
 data=data.merge(text[["id","description_chars"]],on="id",how="left",validate="one_to_one")
 random_manifest=pd.read_csv(ROOT/"kan_hanoi/results/random/splits.csv",dtype={"id":str})
 d=data.merge(random_manifest[["id","split","group"]],on="id",validate="one_to_one")
 # random five seeds, mean prediction per listing for comparisons; paired seeds also preserved.
 model_frames={}
 for model in ["kan_phobert_finetuned_full","xgboost"]:
  f=load_predictions("random",model,SEEDS)
  # average prediction across training seeds per same listing, then analyze each listing once.
  agg=f.groupby("id",as_index=False).agg(actual_log_price=("actual_log_price","first"),
        predicted_log_price=("predicted_log_price","mean"),seed_sd_log=("predicted_log_price","std"))
  agg=agg.merge(d.drop(columns=["actual_log_price","predicted_log_price"],errors="ignore"),on="id",how="left",validate="one_to_one")
  agg["model"]=model;agg["residual_log"]=agg.predicted_log_price-agg.actual_log_price
  agg["actual_vnd"]=np.exp(agg.actual_log_price);agg["predicted_vnd"]=np.exp(agg.predicted_log_price)
  agg["residual_vnd"]=agg.predicted_vnd-agg.actual_vnd
  model_frames[model]=agg
 random=pd.concat(model_frames.values(),ignore_index=True)
 random.groupby("model").apply(metrics,include_groups=False).reset_index().to_csv(O/"random_overall.csv",index=False)
 # Bin by actual price quantiles from random test, common cutpoints.
 te=d[d.split=="test"].copy();q=te.price_vnd.quantile([0,.2,.4,.6,.8,1]).to_numpy();q=np.unique(q)
 for model,g in model_frames.items():
  g["price_quantile"]=pd.cut(g.actual_vnd,bins=q,include_lowest=True,duplicates="drop")
 quant=pd.concat([g.assign(model=m).groupby("price_quantile",observed=True).apply(metrics,include_groups=False).reset_index() for m,g in model_frames.items()])
 quant.to_csv(O/"error_by_price_quantile.csv",index=False)
 # Paired listing-level comparisons, error deltas text minus XGB, based on mean prediction.
 a=model_frames["kan_phobert_finetuned_full"].set_index("id");b=model_frames["xgboost"].set_index("id")
 pair=a[["actual_vnd","actual_log_price","property_type","district","geo_group","area","description_chars"]].join(
 b[["predicted_vnd","predicted_log_price"]].add_prefix("xgb_"),how="inner")
 pair["kan_abs_log_error"]=abs(a.predicted_log_price-a.actual_log_price)
 pair["xgb_abs_log_error"]=abs(pair.xgb_predicted_log_price-pair.actual_log_price)
 pair["delta_abs_log_text_minus_xgb"]=pair.kan_abs_log_error-pair.xgb_abs_log_error
 pair["kan_abs_vnd_error"]=abs(a.predicted_vnd-a.actual_vnd)
 pair["xgb_abs_vnd_error"]=abs(pair.xgb_predicted_vnd-pair.actual_vnd)
 pair["delta_abs_vnd_text_minus_xgb"]=pair.kan_abs_vnd_error-pair.xgb_abs_vnd_error
 pair.reset_index().to_csv(O/"paired_listing_comparison.csv",index=False)
 # Error by categories and description length
 summaries=[]
 for col in ["property_type","district","geo_group"]:
  z=pair.groupby(col).agg(n=("actual_vnd","size"),kan_mae_log=("kan_abs_log_error","mean"),xgb_mae_log=("xgb_abs_log_error","mean"),
      mean_delta_abs_log=("delta_abs_log_text_minus_xgb","mean"),kan_mae_vnd=("kan_abs_vnd_error","mean"),xgb_mae_vnd=("xgb_abs_vnd_error","mean"),mean_delta_abs_vnd=("delta_abs_vnd_text_minus_xgb","mean")).reset_index()
  z.insert(0,"dimension",col);summaries.append(z.rename(columns={col:"group"}))
 pair["description_length_bin"]=pd.qcut(pair.description_chars,4,duplicates="drop")
 z=pair.groupby("description_length_bin",observed=True).agg(n=("actual_vnd","size"),kan_mae_log=("kan_abs_log_error","mean"),xgb_mae_log=("xgb_abs_log_error","mean"),mean_delta_abs_log=("delta_abs_log_text_minus_xgb","mean"),kan_mae_vnd=("kan_abs_vnd_error","mean"),xgb_mae_vnd=("xgb_abs_vnd_error","mean"),mean_delta_abs_vnd=("delta_abs_vnd_text_minus_xgb","mean")).reset_index().rename(columns={"description_length_bin":"group"})
 z.insert(0,"dimension","description_length");summaries.append(z)
 pd.concat(summaries,ignore_index=True).to_csv(O/"error_by_group.csv",index=False)
 # Error tail records for manual error case diagnosis
 tails=[]
 for model,g in model_frames.items():
  g=g.copy();g["abs_error_vnd"]=abs(g.residual_vnd);g["abs_error_log"]=abs(g.residual_log)
  for direction,sub in [("overestimate",g.sort_values("residual_vnd",ascending=False).head(25)),("underestimate",g.sort_values("residual_vnd").head(25))]:
   t=sub[["id","model","property_type","district","geo_group","area","description_chars","actual_vnd","predicted_vnd","residual_vnd","residual_log","abs_error_vnd"]].copy();t["direction"]=direction;tails.append(t)
 pd.concat(tails).to_csv(O/"largest_error_cases.csv",index=False)
 # Across scenarios, each has distinct test population; report separately.
 scenario_rows=[]
 for sc in ["random","temporal","suburban"]:
  seeds=SEEDS if sc=="random" else [42]
  for model in ["kan_phobert_finetuned_full","xgboost"]:
   f=load_predictions(sc,model,seeds)
   if sc=="random":
    f=f.groupby("id",as_index=False).agg(actual_log_price=("actual_log_price","first"),predicted_log_price=("predicted_log_price","mean"))
   f["scenario"]=sc;f["model"]=model
   scenario_rows.append(f.groupby(["scenario","model"]).apply(metrics,include_groups=False).reset_index())
 pd.concat(scenario_rows,ignore_index=True).to_csv(O/"scenario_performance.csv",index=False)
 # Geographic distribution shift on shared feature table and manifests
 manifests={}
 for sc in ["random","temporal","suburban"]:
  manifests[sc]=pd.read_csv(ROOT/f"kan_hanoi/results/{sc}/splits.csv",dtype={"id":str})
 shift=[]
 for sc,m in manifests.items():
  x=data.merge(m[["id","split"]],on="id",how="inner")
  if sc=="random": subsets={"train":x[x.split=="train"],"random_test":x[x.split=="test"]}
  elif sc=="temporal": subsets={"temporal_test":x[x.split=="test"]}
  else: subsets={"suburban_test":x[x.split=="test"]}
  for name,f in subsets.items():
   for col in ["price_vnd","area","bedrooms","toilets","floors","street_frontage","road_width","description_chars"]:
    vals=f[col].dropna()
    shift.append({"scenario":sc,"subset":name,"feature":col,"n":len(vals),"mean":vals.mean(),"median":vals.median(),"p10":vals.quantile(.1),"p90":vals.quantile(.9)})
   for col in ["property_type","district","geo_group"]:
    vc=f[col].value_counts(normalize=True)
    for cat,prop in vc.items():shift.append({"scenario":sc,"subset":name,"feature":col,"category":cat,"proportion":prop,"n":len(f)})
 pd.DataFrame(shift).to_csv(O/"split_feature_distributions.csv",index=False)
 # Retransformation diagnostics: exp(log prediction) is geometric/median-scale prediction.
 ret=[]
 for sc,model in [("random","kan_phobert_finetuned_full"),("random","xgboost"),("temporal","kan_phobert_finetuned_full"),("temporal","xgboost"),("suburban","kan_phobert_finetuned_full"),("suburban","xgboost")]:
  seeds=SEEDS if sc=="random" else [42]; f=load_predictions(sc,model,seeds)
  if sc=="random":f=f.groupby("id",as_index=False).agg(actual_log_price=("actual_log_price","first"),predicted_log_price=("predicted_log_price","mean"),actual_price_vnd=("actual_price_vnd","first"))
  y=f.actual_log_price.to_numpy();p=f.predicted_log_price.to_numpy();actual=f.actual_price_vnd.to_numpy() if "actual_price_vnd" in f else np.exp(y);pred=np.exp(p);res=y-p
  ret.append({"scenario":sc,"model":model,"n":len(f),"geometric_prediction_mean_vnd":pred.mean(),"actual_arithmetic_mean_vnd":actual.mean(),"mean_actual_over_geometric_prediction":np.mean(actual/pred),"log_residual_mean_actual_minus_pred":np.mean(res),"log_residual_variance":np.var(res,ddof=1),"naive_lognormal_factor_exp_var_half":np.exp(np.var(res,ddof=1)/2),"note":"Diagnostic only; no correction applied; estimate is test-conditioned and not suitable for calibration"})
 pd.DataFrame(ret).to_csv(O/"retransformation_diagnostics.csv",index=False)
 # Figures
 plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
 rng=np.random.default_rng(19)
 fig,axs=plt.subplots(1,2,figsize=(10,4.2))
 for ax,(m,g) in zip(axs,model_frames.items()):
  ax.scatter(g.actual_vnd/1e9,g.predicted_vnd/1e9,s=8,alpha=.3)
  lim=max(g.actual_vnd.max(),g.predicted_vnd.max())/1e9;ax.plot([0,lim],[0,lim],color="black",ls="--",lw=1)
  ax.set(title=m.replace("_"," "),xlabel="Actual asking price (bn VND)",ylabel="Predicted asking price (bn VND)")
 fig.tight_layout();fig.savefig(O/"actual_vs_predicted.png",dpi=220);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4.2))
 for ax,(m,g) in zip(axs,model_frames.items()):
  ax.scatter(g.actual_vnd/1e9,g.residual_vnd/1e9,s=8,alpha=.3);ax.axhline(0,color="black",ls="--",lw=1)
  ax.set(title=m.replace("_"," "),xlabel="Actual asking price (bn VND)",ylabel="Residual (predicted − actual, bn VND)")
 fig.tight_layout();fig.savefig(O/"residual_vs_actual.png",dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.5))
 for m,g in model_frames.items():
  ax.boxplot([g.loc[g.price_quantile==q,"residual_vnd"]/1e9 for q in sorted(g.price_quantile.dropna().unique())],positions=np.arange(1,6)+(0 if m=="xgboost" else .15),widths=.14,manage_ticks=False,patch_artist=True,boxprops={"facecolor":"#496a81" if m=="xgboost" else "#167577"})
 ax.set(xlabel="Actual-price quantile (Q1 low to Q5 high)",ylabel="Residual (bn VND)",title="Residuals by actual price quantile")
 ax.axhline(0,color="black",ls="--",lw=1);fig.tight_layout();fig.savefig(O/"error_by_price_quantile.png",dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4.4))
 ax.boxplot([model_frames[m].residual_log for m in model_frames],tick_labels=["KAN-PhoBERT fine-tuned","XGBoost"],showfliers=False)
 ax.axhline(0,color="black",ls="--",lw=1);ax.set(ylabel="Log residual (predicted − actual)",title="Random test residual distributions");fig.tight_layout();fig.savefig(O/"residual_distribution.png",dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.4))
 geo=pair.groupby("geo_group").agg(kan=("kan_abs_log_error","mean"),xgb=("xgb_abs_log_error","mean"),n=("actual_vnd","size"))
 xx=np.arange(len(geo));ax.bar(xx-.18,geo.kan,width=.36,label="KAN–PhoBERT");ax.bar(xx+.18,geo.xgb,width=.36,label="XGBoost")
 ax.set_xticks(xx,geo.index,rotation=20);ax.set_ylabel("Mean absolute log error");ax.set_title("Absolute log error by geographic group");ax.legend(frameon=False)
 for i,row in enumerate(geo.itertuples()):ax.text(i,max(row.kan,row.xgb),f"n={row.n}",ha="center",va="bottom",fontsize=8)
 fig.tight_layout();fig.savefig(O/"error_by_geographic_group.png",dpi=220);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4))
 splits=d[d.split.isin(["train","test"])]
 for ax,col in zip(axs,["price_vnd","area"]):
  vals=[np.log10(splits.loc[splits.split=="train",col]),np.log10(splits.loc[splits.split=="test",col])]
  ax.boxplot(vals,tick_labels=["Train","Random test"],showfliers=False);ax.set_title(col+" (log10 scale)")
 fig.tight_layout();fig.savefig(O/"target_distribution_splits.png",dpi=220);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7.5,4))
 ax.scatter(pair.xgb_abs_log_error,pair.kan_abs_log_error,s=8,alpha=.25)
 lim=max(pair.xgb_abs_log_error.max(),pair.kan_abs_log_error.max());ax.plot([0,lim],[0,lim],ls="--",color="black")
 ax.set(xlabel="XGBoost absolute log error",ylabel="KAN–PhoBERT absolute log error",title="Paired absolute error per listing")
 fig.tight_layout();fig.savefig(O/"paired_error_comparison.png",dpi=220);plt.close(fig)
 print("generated",len(pd.concat(scenario_rows)),"scenario rows",len(pair),"paired listings")
 print("overall",pd.read_csv(O/"random_overall.csv").to_string(index=False))
 print("groups",pd.read_csv(O/"error_by_group.csv").sort_values("mean_delta_abs_log",ascending=False).head(12).to_string(index=False))
 print("retrans",pd.read_csv(O/"retransformation_diagnostics.csv").to_string(index=False))
if __name__=="__main__":main()
