"""FaultVision AI — interactive transmission-line fault analysis dashboard.

Uses the existing trained models and evaluation results. No new dependencies.
"""
from pathlib import Path
from html import escape
import hashlib
import inspect
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st
from model_core import predict, phasors, validated_measurements, CLASSES, SIGNALS

ROOT = Path(__file__).resolve().parent
NAVY = "#102338"
PANEL = "#142b42"
GRID = "#38516a"
ICE = "#d6e6f2"
MUTED = "#92aeca"
CYAN = "#41d4dd"
GREEN = "#43dbac"
AMBER = "#f9bd62"
RED = "#ff7280"
PHASE_COLORS = [AMBER, CYAN, "#c3a3ff"]
LIGHT_INK = "#12283c"
NAMES = {"Vs": "Sending-end voltage", "Is": "Sending-end current",
         "Vr": "Receiving-end voltage", "Ir": "Receiving-end current"}
DESCRIPTIONS = {"Normal": "Healthy operating condition",
                "AG": "Phase A to ground", "BG": "Phase B to ground", "CG": "Phase C to ground",
                "AB": "Phase A to phase B", "BC": "Phase B to phase C", "CA": "Phase C to phase A",
                "ABG": "Phases A and B to ground", "BCG": "Phases B and C to ground",
                "CAG": "Phases C and A to ground", "ABC": "Three-phase short circuit"}

st.set_page_config(page_title="FaultVision AI | Transmission Fault Intelligence",
                   page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root{--ink:#12283c;--muted:#65798d;--border:#dce5ed}
.stApp {background:#f3f6fa}
[data-testid="stMainBlockContainer"], .block-container {max-width:1600px;padding-top:1.65rem;padding-bottom:2rem;}
[data-testid="stSidebar"] {background:#eaf0f6;border-right:1px solid #dce5ed;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1rem;}
[data-testid="stHeader"] {background:rgba(243,246,250,.94);}
.stApp h1,.stApp h2,.stApp h3,.stApp h4 {color:var(--ink);letter-spacing:-.025em}
.stApp [data-testid="stCaptionContainer"] {color:#62788d}
div[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-radius:15px;}
div[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:1.2rem;border-bottom:1px solid #d6e1ec}
div[data-testid="stTabs"] button {font-weight:650;font-size:1rem;color:#526b83}
div[data-testid="stTabs"] button[aria-selected="true"]{color:#087e93}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:#087e93}
.lg-header {background:linear-gradient(112deg,#102338 12%,#15364e 78%,#075d69 145%);
border-radius:18px;padding:22px 26px;color:#eaf5fb;display:flex;align-items:center;justify-content:space-between;
gap:24px;box-shadow:0 8px 22px #11283b13}
.lg-kicker {font-size:.71rem;letter-spacing:.15em;text-transform:uppercase;color:#8bcecf;font-weight:750}
.lg-brand {font-size:clamp(1.75rem,3.1vw,2.6rem);font-weight:780;letter-spacing:-.055em;line-height:1.18;margin:3px 0}
.lg-sub {font-size:.9rem;color:#c0d6e8}
.lg-specs{display:flex;gap:20px;align-items:center;flex-wrap:wrap}
.lg-spec {border-left:1px solid #ffffff24;padding-left:14px;white-space:nowrap}
.lg-spec strong {display:block;color:#f4fafc;font-size:1.05rem}
.lg-spec span {font-size:.73rem;color:#abc7db}
.lg-badge {display:inline-flex;gap:7px;align-items:center;border:1px solid #a7c6d551;border-radius:999px;
padding:4px 10px;color:#c9e5ef;font-size:.72rem;font-weight:650;white-space:nowrap}
.lg-dot {width:7px;height:7px;border-radius:50%;background:#66d3df;display:inline-block}
.lg-kpis {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;}
.lg-kpi {position:relative;background:#fff;border:1px solid #dce5ed;border-radius:14px;
overflow:hidden;padding:16px 17px 13px;min-height:113px;box-shadow:0 2px 8px #142b4208}
.lg-kpi:before {content:"";position:absolute;left:0;top:0;width:4px;height:100%;background:var(--accent,#0d8597)}
.lg-kpi-label {font-size:.78rem;letter-spacing:.025em;font-weight:650;color:#5f758a}
.lg-kpi-value {font-size:clamp(1.25rem,2.2vw,2rem);letter-spacing:-.045em;font-weight:780;color:var(--value,#132b42);line-height:1.22;margin:7px 0 5px;overflow-wrap:anywhere}
.lg-kpi-note{font-size:.75rem;color:#647b90;line-height:1.3}
.lg-section {display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
.lg-section-title {font-size:1.11rem;font-weight:750;color:#142b42;letter-spacing:-.025em}
.lg-section-sub {font-size:.73rem;color:#657f95}
.lg-callout {padding:13px 15px;border-radius:12px;border:1px solid #dce5ed;background:#fff;display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
.lg-alert {font-size:.82rem;color:#9b303c;font-weight:700}
.lg-good {font-size:.82rem;color:#087d64;font-weight:700}
.lg-neutral {font-size:.82rem;color:#3e617c;font-weight:700}
.lg-phase {display:inline-flex;gap:5px;flex-wrap:wrap;align-items:center}
.lg-phase span{padding:5px 9px;border-radius:6px;border:1px solid #dce5ed;font-size:.73rem;font-weight:700;color:#65798d;background:#f2f5f8}
.lg-phase .affected{background:#ffedf0;color:#b73e4c;border-color:#ffd3d9}
.lg-phase .normal{background:#e7f7f1;color:#13825f;border-color:#c5eadd}
.lg-sidebrand {font-size:1.38rem;letter-spacing:-.05em;font-weight:800;color:#102338}
.lg-sidebrand small{display:block;letter-spacing:.07em;color:#5a788c; font-size:.66rem;font-weight:600;margin-top:2px}
.lg-sidepanel {border:1px solid #d4e1ec;border-radius:11px;background:#f7fbfe;padding:12px;margin-top:10px;color:#49657b;font-size:.78rem;line-height:1.55}
.lg-sidepanel strong {color:#142b42}
.lg-method {display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}
.lg-step {padding:13px;background:white;border:1px solid #dce5ed;border-radius:12px;color:#526b83;font-size:.8rem;line-height:1.45}
.lg-step strong{display:block;font-size:.94rem;margin-bottom:6px;color:#142b42}
.lg-foot {border-top:1px solid #d8e3ec;padding-top:12px;color:#657f95;font-size:.77rem}
@media(max-width:1150px){.lg-specs{gap:10px}.lg-spec{padding-left:10px}.lg-kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.lg-method{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:720px){.lg-header{flex-direction:column;align-items:flex-start;padding:18px}.lg-specs{gap:10px}.lg-kpi{padding:12px;min-height:95px}.lg-method{grid-template-columns:1fr}}
</style>
""", unsafe_allow_html=True)

def html(s):
    st.markdown(s, unsafe_allow_html=True)

def kpis(items):
    cards = []
    for label, val, note, accent, value_color in items:
        cards.append(f'<div class="lg-kpi" style="--accent:{accent};--value:{value_color}">'
                     f'<div class="lg-kpi-label">{escape(str(label))}</div>'
                     f'<div class="lg-kpi-value">{escape(str(val))}</div>'
                     f'<div class="lg-kpi-note">{escape(str(note))}</div></div>')
    html('<div class="lg-kpis">' + "".join(cards) + '</div>')

def section(title, subtitle=""):
    html(f'<div class="lg-section"><div class="lg-section-title">{escape(title)}</div>'
         f'<div class="lg-section-sub">{escape(subtitle)}</div></div>')

# Use the newer width argument where supported, without requiring users to
# upgrade older Streamlit versions or triggering the current deprecation warning.
def stretched(fn, *args, **kwargs):
    params = inspect.signature(fn).parameters
    if "width" in params:
        return fn(*args, width="stretch", **kwargs)
    return fn(*args, use_container_width=True, **kwargs)

def show(fig):
    try:
        stretched(st.pyplot, fig)
    finally:
        plt.close(fig)

@st.cache_resource
def load_assets():
    path = ROOT / "models" / "fault_models.joblib"
    if not path.exists():
        raise FileNotFoundError("Run 01_train_model.bat first.")
    return (joblib.load(path),
            json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8")),
            pd.read_csv(ROOT / "results" / "heldout_measurements.csv"),
            pd.read_csv(ROOT / "results" / "confusion_matrix.csv", index_col=0),
            pd.read_csv(ROOT / "results" / "location_benchmark.csv"))

try:
    bundle, metrics, heldout, confusion, locations = load_assets()
except Exception as exc:
    st.error(f"Cannot load the model or results: {exc}. Run 01_train_model.bat and restart the dashboard.")
    st.stop()
if bundle.get("sklearn_version") != sklearn.__version__:
    st.warning("The saved model was trained with a different scikit-learn version. Retrain on this computer if inference fails.")

with st.sidebar:
    html('<div class="lg-sidebrand">⚡ FAULTVISION AI<small>TRANSMISSION FAULT ANALYSIS</small></div>')
    st.divider()
    st.markdown("**Case library**")
    mode = st.radio("Measurement source", ["Held-out test cases", "Upload CSV"])
    if mode == "Upload CSV":
        uploaded = st.file_uploader("CSV with 48 phasor columns", type=["csv"])
        if uploaded is None:
            st.info("Upload a CSV containing your measured phasors. Labels are optional for predictions.")
            st.stop()
        try:
            cases = pd.read_csv(uploaded)
            validated_measurements(cases)
        except Exception as exc:
            st.error(str(exc)); st.stop()
    else:
        cases = heldout.copy()
    cases = cases.reset_index(drop=True)
    allowed = list(range(len(cases)))
    if "fault_type" in cases:
        present = [c for c in CLASSES if c in set(cases.fault_type.astype(str))]
        choice = st.selectbox("Filter by known scenario label", ["All conditions"] + present,
                              format_func=lambda c: c if c=="All conditions" else f"{c} · {DESCRIPTIONS[c]}")
        if choice != "All conditions":
            allowed = [i for i in allowed if str(cases.loc[i, "fault_type"]) == choice]
    def case_name(i):
        return f"{i+1:03d} · {cases.loc[i, 'scenario_id']}" if "scenario_id" in cases else f"Case {i+1}"
    idx = st.selectbox("Select scenario", allowed, format_func=case_name)
    signal = st.selectbox("Signal monitor", SIGNALS, format_func=NAMES.__getitem__)
    st.caption(f"{len(allowed)} selectable cases • {len(cases)} total")
    st.divider()
    html('<div class="lg-sidepanel"><strong>Network configuration</strong><br>'
         '220 kV line-to-line RMS<br>50 Hz · 100 km line<br>Four three-phase measurement channels<br><br>'
         '<strong>Mode:</strong> simulation analysis<br>Not connected to the live grid.</div>')

selected = cases.iloc[[idx]]
try:
    res, probabilities = predict(bundle, selected)
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()
r = res.iloc[0]
actual_type = str(selected.iloc[0]["fault_type"]) if "fault_type" in selected and pd.notna(selected.iloc[0]["fault_type"]) else None
actual_dist = pd.to_numeric(selected.iloc[0].get("fault_km", np.nan), errors="coerce")
pred = str(r.predicted_type)
fault = pred != "Normal"
estimated = float(r.predicted_km) if fault else np.nan
err_m = abs(estimated-actual_dist)*1000 if fault and np.isfinite(actual_dist) else np.nan
score = float(r.class_score)

def dark_fig(size, ncols=1, sharey=False):
    fig, axes = plt.subplots(1, ncols, figsize=size, sharey=sharey)
    fig.patch.set_facecolor(PANEL)
    for ax in np.atleast_1d(axes):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(ICE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(color=GRID, lw=.65, alpha=.6)
        ax.set_axisbelow(True)
    return fig, axes

def line_figure():
    fig, ax = dark_fig((10.8, 2.9))
    ax.grid(False)
    ax.axhline(0, xmin=.063, xmax=.937, color=GRID, lw=11, alpha=.65)
    ax.plot([0,100], [0,0], color=CYAN, lw=2.5, zorder=2)
    for x, title in [(0,"SENDING END"), (100,"RECEIVING END")]:
        ax.scatter(x,0,s=200,marker="s",facecolors=PANEL,edgecolors=CYAN,linewidths=2,zorder=4)
        ax.scatter(x,0,s=32,color=CYAN,zorder=5)
        ax.text(x,.59,title,ha="left" if x==0 else "right",fontsize=9,color=ICE,fontweight="bold")
    if fault:
        ax.plot([estimated,estimated],[0,.21],ls="--",color=RED,lw=1.4)
        ax.scatter(estimated,0,s=320,facecolors="none",edgecolors=RED,linewidths=1.7,zorder=5)
        ax.scatter(estimated,0,s=95,color=RED,marker="D",zorder=6)
        ax.text(np.clip(estimated,7,93),.25,f"AI  {estimated:.3f} km",ha="center",va="bottom",
                color=RED,fontweight="bold",fontsize=11)
    else:
        ax.text(50,.33,"NO FAULT LOCATED",ha="center",color=GREEN,fontweight="bold",fontsize=11)
    if np.isfinite(actual_dist):
        ax.plot([actual_dist,actual_dist],[0,-.23],ls=":",color=GREEN,lw=1.5,zorder=4)
        ax.scatter(actual_dist,-.23,s=48,marker="v",color=GREEN,zorder=5)
        ax.text(np.clip(actual_dist,7,93),-.35,f"True  {actual_dist:.3f} km",ha="center",va="top",color=GREEN,fontsize=10)
    ax.set(xlim=(-10,110),ylim=(-.7,.7),yticks=[],xlabel="Distance from sending end (km)")
    ax.set_xticks(range(0,101,10))
    ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=.045,right=.955,top=.96,bottom=.17)
    return fig

def score_figure():
    fig, ax = dark_fig((4.1, 2.9))
    a = np.linspace(0,np.pi,240)
    ax.plot(np.cos(a),np.sin(a),color=GRID,lw=15,solid_capstyle="round")
    a = np.linspace(np.pi,np.pi*(1-score),240)
    ax.plot(np.cos(a),np.sin(a),color=CYAN if fault else GREEN,lw=15,solid_capstyle="round")
    ax.text(0,.27,f"{score:.1%}",ha="center",fontsize=30,color=ICE,fontweight="bold")
    ax.text(0,.01,"Random Forest vote share",ha="center",fontsize=9,color=MUTED)
    ax.set(xlim=(-1.25,1.25),ylim=(-.2,1.23),aspect="equal")
    ax.axis("off")
    fig.subplots_adjust(left=.01,right=.99,top=.98,bottom=.03)
    return fig

def waveform_figure():
    post, pre = phasors(selected)
    j = SIGNALS.index(signal)
    unit, scale = ("kV",1000) if signal.startswith("V") else ("A",1)
    fig, axs = dark_fig((11.4,3.3),2,sharey=True)
    for ax, t, z, label in [(axs[0], np.arange(.14,.18,1e-4), pre[0,j], "BEFORE FAULT  ·  140–180 ms"),
                              (axs[1], np.arange(.24,.28,1e-4), post[0,j], "FAULT WINDOW  ·  240–280 ms")]:
        wave = np.sqrt(2)*np.real(np.exp(2j*np.pi*50*t[:,None])*z[None,:])/scale
        ax.axhline(0,color=GRID,lw=1)
        for k,color in enumerate(PHASE_COLORS):
            ax.plot(t*1000,wave[:,k],color=color,lw=1.7,label=f"Phase {'ABC'[k]}")
        ax.set_title(label,loc="left",fontsize=10,fontweight="bold",pad=12,color=ICE)
        ax.set_xlabel("Time (ms)")
    axs[0].set_ylabel(unit)
    fig.legend(*axs[1].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.005),
               ncol=3,frameon=False,labelcolor=ICE,fontsize=9)
    fig.subplots_adjust(left=.075,right=.98,top=.88,bottom=.22,wspace=.18)
    return fig

def comparison_figure():
    fig,ax=dark_fig((8,3.3))
    names=["Random Forest only","Impedance only","Hybrid locator"]
    keys=["raw_rf","physics","hybrid_rf"]
    vals=[metrics["location"][k]["mae_km"]*1000 for k in keys]
    ax.barh(names,vals,color=["#7292b0","#487cba",GREEN],height=.52)
    ax.invert_yaxis()
    ax.grid(axis="x");ax.grid(axis="y",visible=False)
    ax.set_xlim(0,max(vals)*1.3)
    for i,v in enumerate(vals):
        ax.text(v+max(vals)*.025,i,f"{v:.1f} m",va="center",color=ICE,fontweight="bold")
    ax.set_xlabel("Mean absolute error (metres) · lower is better")
    fig.subplots_adjust(left=.25,right=.96,top=.94,bottom=.18)
    return fig

def confusion_figure():
    fig,ax=dark_fig((6.6,5.1))
    cm=confusion.reindex(index=CLASSES,columns=CLASSES).to_numpy(dtype=float)
    cmap=LinearSegmentedColormap.from_list("faultvision",["#203b55","#35d0c8"])
    ax.imshow(cm,cmap=cmap,vmin=0,vmax=max(1,np.nanmax(cm)),aspect="equal")
    ax.set_xticks(range(len(CLASSES)),CLASSES,rotation=45,ha="right")
    ax.set_yticks(range(len(CLASSES)),CLASSES)
    ax.grid(False)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j,i,f"{int(cm[i,j])}",ha="center",va="center",fontsize=8,
                    color=NAVY if cm[i,j]>.6*np.nanmax(cm) else MUTED)
    ax.set(xlabel="Predicted condition",ylabel="Actual condition")
    fig.subplots_adjust(left=.16,right=.98,top=.98,bottom=.16)
    return fig

def scatter_figure():
    fig,ax=dark_fig((6.6,5.1))
    ax.plot([0,100],[0,100],"--",color=MUTED,lw=1.2,label="Ideal")
    ax.scatter(locations.actual_km,locations.hybrid_rf_km,s=20,alpha=.85,color=CYAN,label="Hybrid estimate")
    ax.set(xlabel="True distance (km)",ylabel="Estimated distance (km)",xlim=(0,100),ylim=(0,100))
    ax.legend(loc="upper left",frameon=False,labelcolor=ICE,fontsize=9)
    fig.subplots_adjust(left=.15,right=.96,top=.95,bottom=.14)
    return fig

def distribution_figure():
    fig,ax=dark_fig((10,3.1))
    counts=[metrics["class_counts"][c] for c in CLASSES]
    ax.bar(CLASSES,counts,color=[GREEN]+["#4d8eb8"]*(len(CLASSES)-1),width=.63)
    for i,n in enumerate(counts):
        ax.text(i,n+max(counts)*.035,str(n),ha="center",color=ICE,fontsize=10)
    ax.set(ylim=(0,max(counts)*1.25),ylabel="Scenario count")
    ax.grid(axis="y");ax.grid(axis="x",visible=False)
    fig.subplots_adjust(left=.08,right=.98,top=.94,bottom=.15)
    return fig

html(f"""<header class="lg-header">
<div><div class="lg-kicker">⚡ Transmission line monitor</div>
<div class="lg-brand">FaultVision AI</div>
<div class="lg-sub">AI-based fault detection, classification &amp; location</div></div>
<div><div class="lg-specs"><div class="lg-spec"><strong>220 kV</strong><span>Rated voltage</span></div>
<div class="lg-spec"><strong>100 km</strong><span>Line length</span></div>
<div class="lg-spec"><strong>50 Hz</strong><span>Frequency</span></div></div>
<div style="margin-top:12px;text-align:right"><span class="lg-badge"><i class="lg-dot"></i> Simulation analysis</span></div></div>
</header>""")

main, validation, dataset = st.tabs(["⚡ Fault overview", "Model validation", "Dataset & method"])
with main:
    section("Scenario analysis", case_name(idx))
    kpis([
        ("System condition","FAULT" if fault else "NORMAL",DESCRIPTIONS[pred],
         "#e85b67" if fault else "#1bb183","#c33e4d" if fault else "#087d64"),
        ("Predicted fault type",pred, "AI classification", "#138aa0",LIGHT_INK),
        ("Estimated location",f"{estimated:.3f} km" if fault else "—", "From sending end", "#138aa0",LIGHT_INK),
        ("Location error", f"{err_m:.1f} m" if np.isfinite(err_m) else "—",
         "Against known simulation location" if np.isfinite(err_m) else "No reference distance",
         "#28b38b",LIGHT_INK),
    ])
    if actual_type is not None:
        match = actual_type == pred
        verdict = "✓ Correct classification" if match else "Classification mismatch"
        evidence = f"{verdict} · Actual: {actual_type}"
        cls = "lg-good" if match else "lg-alert"
    else:
        evidence = "Prediction only · No ground-truth label supplied"
        cls = "lg-neutral"
    phase_html = ""
    for p in "ABCG":
        label = f"Phase {p}" if p!="G" else "Ground"
        pcls = "affected" if fault and p in pred else ("normal" if not fault else "")
        phase_html += f'<span class="{pcls}">{label}</span>'
    html(f'<div class="lg-callout"><div class="{cls}">{escape(evidence)}</div>'
         f'<div class="lg-phase">{phase_html}</div></div>')

    col1, col2 = st.columns([2.65,1])
    with col1:
        section("Fault location on transmission line", "Two-ended hybrid locator")
        show(line_figure())
    with col2:
        section("Classifier score", "Vote share")
        show(score_figure())
        st.caption("Vote share is not a calibrated probability or field reliability estimate.")

    if fault:
        kpis([
            ("Impedance-only",f"{float(r.physics_km):.3f} km","Electrical model baseline","#7796b3",LIGHT_INK),
            ("Random Forest-only",f"{float(r.raw_rf_km):.3f} km","Data-driven estimate","#7796b3",LIGHT_INK),
            ("Hybrid estimate",f"{estimated:.3f} km","Impedance + residual RF","#138aa0",LIGHT_INK),
            ("Actual location",f"{actual_dist:.3f} km" if np.isfinite(actual_dist) else "—","Simulation reference","#28b38b",LIGHT_INK)
        ])

    section(f"Signal monitor · {NAMES[signal]}", "50 Hz fundamental reconstruction")
    show(waveform_figure())
    st.caption("These are sinusoidal reconstructions from measured RMS phasors. Raw switching transients and DC offsets are not present in the CSV.")
    with st.expander("Phase measurements and all classifier vote scores"):
        post, pre = phasors(selected)
        measurements=[]
        for j,s in enumerate(SIGNALS):
            for k,p in enumerate("ABC"):
                measurements.append({"Signal":s,"Phase":p,"Pre-fault RMS":round(abs(pre[0,j,k]),3),
                                     "Fault-time RMS":round(abs(post[0,j,k]),3),"Unit":"V" if s.startswith("V") else "A"})
        stretched(st.dataframe,pd.DataFrame(measurements),hide_index=True)
        votes=pd.DataFrame({"Condition":bundle["classifier"].classes_,"Vote share":probabilities[0]})
        fig,ax=dark_fig((10,2.7))
        ax.bar(votes.Condition,votes["Vote share"]*100,color=[CYAN if c==pred else "#476682" for c in votes.Condition])
        ax.set(ylabel="Vote share (%)",ylim=(0,106))
        fig.subplots_adjust(left=.09,right=.98,bottom=.17,top=.94)
        show(fig)
    with st.expander("Batch predictions and CSV export"):
        batchkey=hashlib.sha256(pd.util.hash_pandas_object(cases,index=True).values.tobytes()).hexdigest()
        if st.button("Predict every row",type="primary"):
            with st.spinner("Running inference..."):
                batch,_=predict(bundle,cases)
                ids=cases[[c for c in ("scenario_id","fault_type","fault_km") if c in cases]]
                st.session_state["lg_batch"]=(batchkey,ids.join(batch))
        saved=st.session_state.get("lg_batch")
        if saved is not None and saved[0]==batchkey:
            stretched(st.dataframe,saved[1],hide_index=True)
            st.download_button("Download batch predictions",saved[1].to_csv(index=False).encode("utf-8"),
                               "batch_predictions.csv","text/csv")

with validation:
    section("Held-out model performance", "Stratified 80/20 scenario-level split")
    kpis([
        ("Detection accuracy",f"{metrics['fault_detection_accuracy']:.1%}","Normal vs fault","#28b38b",LIGHT_INK),
        ("Classification accuracy",f"{metrics['classification_accuracy']:.1%}","11 operating conditions","#28b38b",LIGHT_INK),
        ("Macro F1",f"{metrics['macro_f1']:.3f}","Across all classes","#138aa0",LIGHT_INK),
        ("Hybrid location MAE",f"{metrics['location']['hybrid_rf']['mae_km']*1000:.1f} m",
         f"{metrics['actual_fault_test_cases']} actual faulty test cases","#138aa0",LIGHT_INK)
    ])
    st.caption(f"{metrics['train_cases']} training / {metrics['test_cases']} held-out test scenarios • {metrics['false_alarms']} false alarms • {metrics['missed_faults']} missed faults")
    a,b=st.columns(2)
    with a:
        section("Confusion matrix","Actual vs predicted classes")
        show(confusion_figure())
    with b:
        section("Location agreement","Held-out faulty scenarios")
        show(scatter_figure())
    section("Distance-estimation benchmark","Mean absolute error")
    show(comparison_figure())
    with st.expander("Detailed distance-error metrics"):
        comparison=pd.DataFrame(metrics["location"]).T.mul(1000).round(2)
        comparison=comparison.reindex(["raw_rf","physics","hybrid_rf"])[["mae_km","rmse_km","p95_abs_error_km","max_abs_error_km"]]
        comparison.index=["Random Forest only","Impedance only","Hybrid"]
        comparison.columns=["MAE (m)","RMSE (m)","95th percentile (m)","Maximum error (m)"]
        stretched(st.dataframe,comparison)
    st.info("Evaluation uses held-out cases from the same simulated network. Other networks, variable source/load conditions, sensor noise and field measurements were not validated.")
    pp=ROOT/"results"/"test_predictions.csv"
    st.download_button("Download held-out predictions",pp.read_bytes(),pp.name,"text/csv")

with dataset:
    section("Simulated training dataset", "MATLAB / Simscape Electrical")
    kpis([
        ("Total cases",metrics["total_cases"],"Independent simulation runs","#138aa0",LIGHT_INK),
        ("Training cases",metrics["train_cases"],"80% subset","#138aa0",LIGHT_INK),
        ("Test cases",metrics["test_cases"],"20% held out","#28b38b",LIGHT_INK),
        ("Input measurements",48,"Real and imaginary phasor components","#138aa0",LIGHT_INK),
    ])
    section("Class distribution","Normal + 10 short-circuit conditions")
    show(distribution_figure())
    section("Analysis pipeline")
    html('<div class="lg-method">'
         '<div class="lg-step"><strong>MATLAB / Simulink</strong>Generate three-phase fault scenarios.</div>'
         '<div class="lg-step"><strong>Phasor features</strong>Extract voltage and current before and during faults.</div>'
         '<div class="lg-step"><strong>Random Forest</strong>Detect normal operation or identify the fault type.</div>'
         '<div class="lg-step"><strong>Hybrid locator</strong>Estimate distance using the impedance model and learned residual.</div>'
         '<div class="lg-step"><strong>FaultVision AI</strong>Inspect predictions, errors and validation results.</div>'
         '</div>')
    st.markdown("**Input isolation:** fault labels, resistance settings, line-section lengths and true fault distances are excluded from prediction features.")
    st.caption(f"Dataset: {metrics['dataset']} • scikit-learn {metrics['versions']['scikit_learn']}")

html('<div class="lg-foot">FaultVision AI • MATLAB/Simulink + Python • Educational simulation prototype, not a live protection relay.</div>')
