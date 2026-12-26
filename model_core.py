"""Shared feature extraction, physics-informed distance estimate and prediction."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

SIGNALS = ("Vs", "Is", "Vr", "Ir")
PHASES = "ABC"
CLASSES = ("Normal", "AG", "BG", "CG", "AB", "BC", "CA", "ABG", "BCG", "CAG", "ABC")
MEASUREMENT_COLUMNS = [f"{s}_{p}_{k}" for s in SIGNALS for p in PHASES
                       for k in ("re", "im", "pre_re", "pre_im")]
VBASE = 220e3 / np.sqrt(3)       # phase-to-ground RMS voltage
IBASE = 100e6 / (np.sqrt(3) * 220e3)
LENGTH_KM = 100.0
FREQUENCY_HZ = 50.0
A = np.exp(2j * np.pi / 3)
SEQ = np.array([[1, 1, 1], [1, A*A, A], [1, A, A*A]], dtype=complex)
SEQ_INV = np.linalg.inv(SEQ)
W = 2*np.pi*FREQUENCY_HZ
# These are the exact project settings (per km), NOT learned labels.
Z = SEQ @ np.diag([0.3+1j*W*3.66e-3, 0.085+1j*W*1.273e-3,
                  0.085+1j*W*1.273e-3]) @ SEQ_INV
Y = SEQ @ np.diag([1j*W*0.008e-6, 1j*W*0.012e-6,
                  1j*W*0.012e-6]) @ SEQ_INV


def validated_measurements(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in MEASUREMENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing measurement columns: " + ", ".join(missing))
    x = df[MEASUREMENT_COLUMNS].apply(pd.to_numeric, errors="raise")
    if len(x) == 0 or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Measurements must contain at least one row and only finite numbers.")
    return x


def phasors(df: pd.DataFrame):
    """Return arrays (rows, terminals/quantities, phases) of complex RMS phasors."""
    x = validated_measurements(df).to_numpy().reshape(-1, 4, 3, 4)
    return x[..., 0] + 1j*x[..., 1], x[..., 2] + 1j*x[..., 3]


def measurement_features(df: pd.DataFrame) -> pd.DataFrame:
    """No fault label, resistance, distance, line-section length or scenario ID enters X."""
    post, pre = phasors(df)
    base = np.array([VBASE, IBASE, VBASE, IBASE])[None, :, None]
    post, pre = post/base, pre/base
    delta = post - pre
    out = {}
    for i,s in enumerate(SIGNALS):
        for j,p in enumerate(PHASES):
            q, qpre, dq = post[:,i,j], pre[:,i,j], delta[:,i,j]
            for tag,v in (("real_pu",q.real),("imag_pu",q.imag),("magnitude_pu",abs(q)),
                          ("pre_magnitude_pu",abs(qpre)),("delta_real_pu",dq.real),
                          ("delta_imag_pu",dq.imag),("delta_abs_pu",abs(dq)),
                          ("mag_ratio",abs(q)/np.maximum(abs(qpre),1e-5))):
                out[f"{s}_{p}_{tag}"] = v
        sq = post[:,i,:] @ SEQ_INV.T
        sqpre = pre[:,i,:] @ SEQ_INV.T
        for j in range(3):
            out[f"{s}_seq{j}_mag_pu"] = abs(sq[:,j])
            out[f"{s}_seq{j}_delta_pu"] = abs(sq[:,j]-sqpre[:,j])
    # Compensated differential current signals in per-unit.
    diff = post[:,1,:] - post[:,3,:]
    diffpre = pre[:,1,:] - pre[:,3,:]
    for j,p in enumerate(PHASES):
        out[f"Idiff_{p}_mag_pu"] = abs(diff[:,j])
        out[f"Idiff_{p}_delta_pu"] = abs(diff[:,j]-diffpre[:,j])
    return pd.DataFrame(out, index=df.index)


def physics_distance(df: pd.DataFrame) -> np.ndarray:
    """Approximate two-ended nominal-pi locator.
    If the junction is d km from the sending end, both estimates of its voltage
    must be equal: Vfs = Vs - d Z (Is - d Y Vs/2)
    and Vfr = Vr + (100-d) Z (Ir + (100-d) Y Vr/2).
    Minimize their complex mismatch over the physical line. Does not use actual d.
    Neglects the small parasitics and assumes synchronized, correctly oriented
    phasors. This is a benchmark, not a production protection algorithm.
    """
    p, _ = phasors(df)
    estimates = []
    for vs,is_,vr,ir in p:
        # Residual = a + b*d + c*d^2 (d in km).
        def cost(d):
            r = LENGTH_KM-d
            vfs = vs-d*(Z@(is_-d*(Y@vs)/2))
            vfr = vr+r*(Z@(ir+r*(Y@vr)/2))
            e=(vfs-vfr)/VBASE
            return float(np.vdot(e,e).real)
        ans = minimize_scalar(cost, bounds=(0,LENGTH_KM), method="bounded",
                              options={"xatol":1e-6})
        if not ans.success:
            raise RuntimeError("Impedance-based location estimate failed.")
        estimates.append(float(ans.x))
    return np.asarray(estimates)


def hybrid_features(x: pd.DataFrame, phys: np.ndarray) -> pd.DataFrame:
    return x.assign(physics_estimate_pu=np.asarray(phys)/LENGTH_KM)


def predict(bundle: dict, df: pd.DataFrame) -> tuple[pd.DataFrame,np.ndarray]:
    x = measurement_features(df)
    p = bundle["classifier"].predict_proba(x)
    predicted = bundle["classifier"].classes_[np.argmax(p,axis=1)]
    fault = predicted != "Normal"
    y = pd.DataFrame({"predicted_type":predicted,"class_score":p.max(axis=1),
                      "predicted_km":np.nan,"physics_km":np.nan,"raw_rf_km":np.nan},index=df.index)
    if fault.any():
        xx=x.loc[fault]
        base=physics_distance(df.loc[fault])
        raw=bundle["raw_locator"].predict(xx)
        corr=bundle["residual_locator"].predict(hybrid_features(xx,base))
        y.loc[fault,"physics_km"]=base
        y.loc[fault,"raw_rf_km"]=np.clip(raw,0,LENGTH_KM)
        y.loc[fault,"predicted_km"]=np.clip(base+corr,0,LENGTH_KM)
    return y,p
