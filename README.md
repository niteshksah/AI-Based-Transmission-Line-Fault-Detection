# FaultVision AI

**AI-Based Fault Detection, Classification and Location in Transmission Lines**

An electrical engineering simulation and machine learning project combining MATLAB/Simulink, Simscape Electrical and Python. FaultVision AI detects abnormal operating conditions, classifies short-circuit faults, estimates their distance from the sending end, and presents the predictions in an interactive Streamlit dashboard.

![FaultVision AI dashboard showing an A-to-ground fault](screenshots/AG_fault_dashboard.png)

## Key results

| Metric | Held-out simulation results |
|---|---:|
| Total simulation scenarios | 440 |
| Training scenarios | 352 |
| Held-out testing scenarios | 88 |
| Fault detection accuracy | 100% |
| Fault classification accuracy | 100% |
| Macro F1 score | 1.000 |
| False alarms / missed faults | 0 / 0 |
| Hybrid fault location mean absolute error (MAE) | 23.2 m |

These results are from the held-out test set of a single simulated power network, not real-grid measurements. Location MAE is computed on 80 faulty test scenarios. The reported numbers are rounded from the locally retrained model's evaluation.

## Network configuration

| Parameter | Value |
|---|---|
| Rated line-to-line voltage | 220 kV RMS |
| Transmission line length | 100 km |
| Frequency | 50 Hz |
| Source short-circuit level | 5 GVA |
| Source X/R ratio | 15 |
| Fault inception and clearing | 0.20 s and 0.30 s |
| Simulation environment | MATLAB R2026a / Simulink / Simscape Electrical |
| Measurements | Vs, Is, Vr, Ir (three phases at both terminals) |

The line consists of two nominal-pi sections with a movable fault junction. Its total length remains 100 km when the simulated fault position changes.

![Simulink three-phase transmission line model](screenshots/simulink_model.png)

### Simulink scope recordings

| Sending end | Receiving end |
|---|---|
| ![Sending-end voltage](screenshots/sending_end_voltage.png) | ![Receiving-end voltage](screenshots/receiving_end_voltage.png) |
| ![Sending-end current](screenshots/sending_end_current.png) | ![Receiving-end current](screenshots/receiving_end_current.png) |

## Dataset and fault types

The dataset contains one row per simulation. Each condition has 40 scenarios, split into 32 training cases and 8 testing cases using a stratified 80/20 split with seed 42.

| Condition | Fault classes | Cases |
|---|---|---:|
| Normal | Normal | 40 |
| Single line-to-ground | AG, BG, CG | 120 |
| Line-to-line | AB, BC, CA | 120 |
| Double line-to-ground | ABG, BCG, CAG | 120 |
| Three-phase | ABC | 40 |
| **Total** | **11 conditions** | **440** |

Input measurements consist of 48 real and imaginary fundamental RMS phasor components of sending-end and receiving-end voltage/current, before and during the fault. The pre-fault and fault-time windows are 140–180 ms and 240–280 ms, respectively.

The scenario ID, known fault type, actual fault distance, fault resistance and actual section lengths are excluded from input features. Fault labels and distances are used as supervised learning targets and for evaluation.

## Methodology

```mermaid
flowchart TD
    A["MATLAB / Simscape Electrical"] --> B["440 labelled fault simulation scenarios"]
    B --> C["Voltage and current phasors — Vs, Is, Vr, Ir"]
    C --> D["Feature extraction"]
    D --> E["Random Forest classifier"]
    E --> F{"Fault detected?"}
    F -->|No| G["Normal condition"]
    F -->|Yes| H["Fault classification"]
    H --> I["Two-ended nominal-pi electrical estimate"]
    I --> J["Random Forest residual correction"]
    J --> K["Estimated fault location"]
    G --> L["FaultVision AI dashboard"]
    K --> L
```

The classifier uses normalized measurement changes and symmetrical-component features. The hybrid locator first estimates the fault distance by minimizing the mismatch between fault-point voltages calculated from both line ends using the known sequence impedance and shunt capacitance. A Random Forest regressor then learns the remaining location error from the training scenarios.

The hybrid locator assumes synchronized terminal phasors and the sensor orientation in this model. A Random Forest-only locator and an impedance-only locator serve as benchmarks.

## Dashboard demonstration

| Condition | Dashboard | Reconstructed 50 Hz voltage |
|---|---|---|
| Normal | [View](screenshots/normal_condition.png) | [View](screenshots/normal_voltage_waveform.png) |
| AG – line-to-ground | [View](screenshots/AG_fault_dashboard.png) | [View](screenshots/AG_voltage_waveform.png) |
| AB – line-to-line | [View](screenshots/AB_fault_dashboard.png) | [View](screenshots/AB_voltage_waveform.png) |
| ABG – double line-to-ground | [View](screenshots/ABG_fault_dashboard.png) | [View](screenshots/ABG_voltage_waveform.png) |
| ABC – three-phase fault | [View](screenshots/ABC_fault_dashboard.png) | [View](screenshots/ABC_voltage_waveform.png) |

The dashboard supports held-out case selection, filtering by known scenario label, CSV upload with measurement-only inputs, phase highlighting, fault location visualization, classifier vote share, voltage/current reconstruction, model validation and batch prediction export.

The dashboard's sinusoidal graphs are reconstructed from fitted fundamental phasors; they do not reproduce the raw switching transients visible in the Simulink scope recordings.

## Model evaluation and benchmark

| Method | Mean absolute location error |
|---|---:|
| Random Forest only | 349.0 m |
| Electrical impedance method | 112.0 m |
| Physics-informed hybrid (impedance + Random Forest) | **23.2 m** |

The hybrid method reduces MAE by approximately 93.4% relative to the Random Forest-only benchmark in the held-out simulated test set.

![Held-out confusion matrix and location comparison](screenshots/model_validation.png)

## Run locally

The tested environment is Python 3.11.9. Install the versions specified in `requirements.txt` to match the saved model.

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

On Windows, the same setup can be performed using `00_install_dependencies.bat` and `02_launch_dashboard.bat`.

To reproduce training and check the saved model:

```bash
python train_model.py
python test_pipeline.py
```

To run the MATLAB portion, open `Transmission_Fault_AI.slx` with MATLAB/Simulink and Simscape Electrical. In the MATLAB Command Window, run:

```matlab
T = generate_fault_dataset(40);
```

This performs 440 simulations. Move the resulting complete CSV to `data/` and select it explicitly using `python train_model.py --csv data/your_dataset.csv` if there is more than one complete dataset.

### Deploy on Streamlit Community Cloud

Use [Streamlit Community Cloud](https://share.streamlit.io/) with this GitHub repository, branch `main`, main file `dashboard.py`, and Python 3.11. The deployed dashboard can run directly using the packaged model and results; it does not require a MATLAB installation. Streamlit's free hosting is subject to its resource and availability limits.

## Repository structure

```text
.
├── Transmission_Fault_AI.slx
├── generate_fault_dataset.m
├── dashboard.py
├── model_core.py
├── train_model.py
├── test_pipeline.py
├── requirements.txt
├── data/           # 440-case simulated dataset
├── models/         # Saved classifier and locator bundle
├── results/        # Metrics, scenario split, plots and predictions
├── screenshots/    # Actual MATLAB and dashboard screenshots
├── 00_install_dependencies.bat
├── 01_train_model.bat
└── 02_launch_dashboard.bat
```

## Limitations

- Data was generated from a single simulated network at a fixed source and load configuration; fault positions and resistances were varied.
- Sensor noise, alternate grid topologies, different operating points and real field measurements were not evaluated.
- The reported perfect classification accuracy applies only to the 88 held-out simulated scenarios.
- Random Forest vote share is not a calibrated probability or proof of reliability.
- This project is an educational simulation prototype, not a commissioned or certified protection relay.

