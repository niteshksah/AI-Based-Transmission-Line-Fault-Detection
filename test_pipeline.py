"""Verify the saved bundle and isolated held-out inference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from model_core import MEASUREMENT_COLUMNS, measurement_features, predict

root=Path(__file__).resolve().parent
bundle=joblib.load(root/"models/fault_models.joblib")
m=json.loads((root/"results/metrics.json").read_text())
d=pd.read_csv(root/"results/heldout_measurements.csv")
split=pd.read_csv(root/"results/scenario_split.csv")
assert split.scenario_id.is_unique
assert len(split)==m["total_cases"]
assert len(d)==m["test_cases"]
assert set(d.scenario_id)==set(split.loc[split.split=="test","scenario_id"])
# Prove that removing all label/metadata fields leaves predictions unchanged.
only_measurements=d[MEASUREMENT_COLUMNS]
pd.testing.assert_frame_equal(measurement_features(d),measurement_features(only_measurements))
a,p=predict(bundle,d)
b,q=predict(bundle,only_measurements)
pd.testing.assert_frame_equal(a,b)
np.testing.assert_allclose(p,q)
assert np.isclose((a.predicted_type==d.fault_type).mean(),m["classification_accuracy"])
normal=a.predicted_type=="Normal"
assert a.loc[normal,"predicted_km"].isna().all()
assert a.loc[~normal,"predicted_km"].between(0,100).all()
actual_fault=(d.fault_type!="Normal")&~normal
mae=np.abs(a.loc[actual_fault,"predicted_km"]-d.loc[actual_fault,"fault_km"]).mean()
assert np.isclose(mae,m["operational_location_mae_km"])
print(f"PASS: {len(d)} held-out cases; measurement-only inference; MAE {mae:.6f} km.")
