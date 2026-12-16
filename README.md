# HOSA ultrasound elastography prototype

This Python simulator generates RF echoes for the planned 5P6 probe and pic0rick setup. It estimates shear-wave speed and stiffness using a phase fit, with optional learned weights for unreliable depth rows. The current results come from simulations.

## Run locally

```powershell
python -m pip install -r requirements.txt
python hosa_ml.py simulate liver.npz --stiffness-kpa 12
python hosa_ml.py measure liver.npz --method robust
python hosa_ml.py train
python hosa_ml.py measure liver.npz --method waveform-ml
```

The default simulation uses a 5 MHz probe, 60 MS/s RF capture, a 50 Hz mechanical burst, and a nominal effective line rate of 3,000 Hz. Device captures should include `rf_matrix`, `fs`, `prf`, and `fc`. You can supply `--fc` explicitly when the capture lacks that field.

For a scan using segmented anatomy, obtain an original [3D-IRCADb-01 case ZIP](https://www.ircad.fr/research-and-development/data-sets/liver-segmentation-3d-ircadb-01/) and pass it to `simulate` with `--ircad-case path-to-case.zip`. The CT masks supply the anatomy. The simulator supplies the stiffness and motion.

The current benchmark compares simulation errors and retakes across unweighted, robust, and learned fits. Device calibration and validation require physical measurements.

The default measurement fits the full motion waveform with learned depth weights. Choose `--method waveform` to run the full waveform fit with robust weights and no model file, or `--method ml` for the older learned phase-only fit.
