"""Train, evaluate and save models using the actual MATLAB-generated CSV."""
from pathlib import Path
import argparse,json,platform
import numpy as np
import pandas as pd
import sklearn,joblib,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,f1_score,
    classification_report,confusion_matrix,mean_absolute_error,mean_squared_error)
from model_core import (CLASSES,MEASUREMENT_COLUMNS,measurement_features,physics_distance,
                        hybrid_features,predict,LENGTH_KM)

ROOT=Path(__file__).resolve().parent
SEED=42

def path_default():
    choices=sorted((ROOT/"data").glob("fault_dataset_*.csv"))
    choices=[p for p in choices if "pilot" not in p.name]
    if not choices:
        raise FileNotFoundError("Put the complete MATLAB dataset in the data folder.")
    if len(choices)!=1:
        raise ValueError("Multiple datasets found. Run python train_model.py --csv PATH")
    return choices[0]

def distance_metrics(actual,est):
    e=np.abs(np.asarray(est)-np.asarray(actual))
    return {"mae_km":float(e.mean()),"rmse_km":float(np.sqrt(np.mean(e*e))),
            "p95_abs_error_km":float(np.quantile(e,.95)),"max_abs_error_km":float(e.max())}

def plot_results(out,df,cm,actual,raw,physics,hybrid,metrics):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(9,7.6))
    m=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(CLASSES)),CLASSES,rotation=45,ha="right")
    ax.set_yticks(range(len(CLASSES)),CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=9,
                    color="white" if cm[i,j]>.5*cm.max() else "#17243a")
    ax.set(xlabel="Predicted operating condition",ylabel="Actual operating condition",
           title=f"Fault classification | Held-out scenarios (n={metrics['test_cases']})")
    fig.colorbar(m,ax=ax,shrink=.8,label="Cases")
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5.5))
    ax.scatter(actual,raw,s=25,alpha=.55,label="Random Forest only",color="#94a3b8")
    ax.scatter(actual,hybrid,s=22,alpha=.8,label="Physics + Random Forest",color="#167e86")
    ax.plot([0,100],[0,100],"--",color="#475569",label="Ideal")
    ax.set(xlabel="Actual fault location (km)",ylabel="Predicted location (km)",
           title="Held-out fault location estimates",xlim=(0,100),ylim=(0,100))
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(out/"fault_location.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    names=["RF only","Physics only","Hybrid: physics + RF"]
    keys=["raw_rf","physics","hybrid_rf"]
    vals=[metrics["location"][k]["mae_km"] for k in keys]
    ax.barh(names,vals,color=["#94a3b8","#476f9f","#167e86"])
    ax.invert_yaxis()
    for j,v in enumerate(vals): ax.text(v+max(vals)*.025,j,f"{v:.3f} km",va="center")
    ax.set(xlabel="Mean absolute error (km; lower is better)",xlim=(0,max(vals)*1.4),
           title=f"Location benchmark | {len(actual)} actual fault test scenarios")
    ax.grid(axis="x",alpha=.15);fig.tight_layout()
    fig.savefig(out/"location_comparison.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    counts=df.fault_type.value_counts().reindex(CLASSES)
    ax.bar(counts.index,counts,color="#167e86")
    ax.set(ylabel="Simulated scenarios",title="Dataset class distribution",ylim=(0,max(counts)*1.2))
    for j,v in enumerate(counts): ax.text(j,v+1,str(v),ha="center",fontsize=9)
    fig.tight_layout();fig.savefig(out/"dataset_distribution.png",dpi=180);plt.close(fig)

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--csv", type=Path);a=pa.parse_args()
    source=a.csv or path_default()
    d=pd.read_csv(source)
    if not {"scenario_id","fault_type","fault_km"}.issubset(d.columns):
        raise ValueError("Training CSV must include scenario_id, fault_type and fault_km.")
    d=d.reset_index(drop=True);labels=d.fault_type.astype(str)
    if set(labels)!=set(CLASSES) or labels.value_counts().min()<5:
        raise ValueError("Use the completed dataset: all 11 classes and at least five cases per class.")
    if d.scenario_id.duplicated().any():
        raise ValueError("Duplicate scenario IDs; each row must represent one simulation.")
    km=pd.to_numeric(d.fault_km,errors="raise")
    fault=labels!="Normal"
    if not km[fault].between(0,LENGTH_KM).all():
        raise ValueError("Every faulty scenario must have a valid fault distance in km.")
    if km[~fault].notna().any():
        raise ValueError("Normal scenarios must have no fault distance.")
    x=measurement_features(d)
    tr,te=train_test_split(np.arange(len(d)),test_size=.2,stratify=labels,random_state=SEED)
    ftr=tr[fault.iloc[tr].to_numpy()];fte=te[fault.iloc[te].to_numpy()]
    print(f"Dataset: {len(d)} scenarios; {len(tr)} training; {len(te)} independent held-out test.")
    clf=RandomForestClassifier(n_estimators=350,max_features="sqrt",min_samples_leaf=1,
        class_weight="balanced",random_state=SEED,n_jobs=-1)
    clf.fit(x.iloc[tr],labels.iloc[tr])
    raw=RandomForestRegressor(n_estimators=350,max_features=.8,min_samples_leaf=2,
        random_state=SEED+1,n_jobs=-1)
    raw.fit(x.iloc[ftr],km.iloc[ftr])
    base_tr=physics_distance(d.iloc[ftr])
    # Train a Random Forest to predict the remaining error of the fixed electrical
    # benchmark, using only measured phasor-derived features.
    resid=RandomForestRegressor(n_estimators=350,max_features=.8,min_samples_leaf=2,
        random_state=SEED+2,n_jobs=-1)
    resid.fit(hybrid_features(x.iloc[ftr],base_tr),km.iloc[ftr].to_numpy()-base_tr)
    bundle={"classifier":clf,"raw_locator":raw,"residual_locator":resid,
            "sklearn_version":sklearn.__version__,"feature_names":list(x.columns),
            "measurement_columns":MEASUREMENT_COLUMNS,"source_filename":source.name}
    result,_=predict(bundle,d.iloc[te])
    pred=result.predicted_type.to_numpy(); y=labels.iloc[te].to_numpy()
    base_te=physics_distance(d.iloc[fte])
    raw_te=np.clip(raw.predict(x.iloc[fte]),0,LENGTH_KM)
    hybrid_te=np.clip(base_te+resid.predict(hybrid_features(x.iloc[fte],base_te)),0,LENGTH_KM)
    actual=km.iloc[fte].to_numpy()
    coverage=(result.loc[d.index[fte],"predicted_type"]!="Normal").to_numpy()
    cm=confusion_matrix(y,pred,labels=CLASSES)
    metrics={
      "dataset":source.name,"total_cases":len(d),"train_cases":len(tr),"test_cases":len(te),
      "actual_fault_test_cases":len(fte),"seed":SEED,
      "class_counts":labels.value_counts().reindex(CLASSES).astype(int).to_dict(),
      "classification_accuracy":float(accuracy_score(y,pred)),
      "balanced_accuracy":float(balanced_accuracy_score(y,pred)),
      "macro_f1":float(f1_score(y,pred,average="macro")),
      "fault_detection_accuracy":float(accuracy_score(y!="Normal",pred!="Normal")),
      "missed_faults":int(((y!="Normal")&(pred=="Normal")).sum()),
      "false_alarms":int(((y=="Normal")&(pred!="Normal")).sum()),
      "location":{"raw_rf":distance_metrics(actual,raw_te),
                  "physics":distance_metrics(actual,base_te),
                  "hybrid_rf":distance_metrics(actual,hybrid_te)},
      "operational_location_coverage":float(coverage.mean()),
      "operational_location_mae_km":float(mean_absolute_error(actual[coverage],hybrid_te[coverage])) if coverage.any() else None,
      "classification_report":classification_report(y,pred,labels=CLASSES,output_dict=True,zero_division=0),
      "versions":{"python":platform.python_version(),"numpy":np.__version__,
                  "pandas":pd.__version__,"scikit_learn":sklearn.__version__},
      "limitations":"Synthetic data from one simulation network, fixed source/load and frequency; no external electrical system validation. Location benchmark metrics evaluate all actual faulty test cases, with operational gating coverage separately reported."
    }
    out=ROOT/"results";modeldir=ROOT/"models";out.mkdir(exist_ok=True);modeldir.mkdir(exist_ok=True)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/"confusion_matrix.csv",index_label="actual")
    pred_table=d.iloc[te][["scenario_id","fault_type","fault_km"]].join(result)
    pred_table.to_csv(out/"test_predictions.csv",index=False)
    pd.DataFrame({"scenario_id":d.scenario_id,"split":np.where(d.index.isin(te),"test","train")}).to_csv(out/"scenario_split.csv",index=False)
    d.iloc[te].to_csv(out/"heldout_measurements.csv",index=False)
    pd.DataFrame({"scenario_id":d.loc[fte,"scenario_id"].to_numpy(),"actual_km":actual,
                  "raw_rf_km":raw_te,"physics_km":base_te,"hybrid_rf_km":hybrid_te}).to_csv(out/"location_benchmark.csv",index=False)
    pd.DataFrame(metrics["classification_report"]).T.to_csv(out/"classification_report.csv",index_label="class")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    joblib.dump(bundle,modeldir/"fault_models.joblib",compress=3)
    plot_results(out,d,cm,actual,raw_te,base_te,hybrid_te,metrics)
    print(f"Fault detection accuracy: {metrics['fault_detection_accuracy']:.2%}")
    print(f"11-class classification accuracy: {metrics['classification_accuracy']:.2%}")
    print(f"Random Forest-only location MAE: {metrics['location']['raw_rf']['mae_km']:.3f} km")
    print(f"Physics-only location MAE: {metrics['location']['physics']['mae_km']:.3f} km")
    print(f"Hybrid location MAE: {metrics['location']['hybrid_rf']['mae_km']:.3f} km")
    print("Models and test plots saved in models/ and results/.")

if __name__=="__main__": main()
