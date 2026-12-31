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

The default simulation uses a 5 MHz probe, 60 MS/s RF capture, a 50 Hz mechanical burst, and a nominal effective line rate of 3,000 Hz. Device captures should include `rf_matrix`, `fs`, `prf`, and `fc`. You can supply `--fc` explicitly when the capture lacks that field. Use model files you trained or that come from a trusted source.

## Simulation settings

The `train` command defaults to **48 simulated scans** with **36 for training and 12 for evaluation**. The standard training preset uses 400 liver scatterers per capture. Use `train --rf-backend bandlimited --samples 96 --model candidate.joblib` to try the faster acoustic simulator and save a separate model. Training requires at least eight usable captures in the training split. The physiological simulation generates 80 ms of RF by default, or 240 lines at 3,000 Hz. Use `--duration-ms 60` on `simulate` to test a shorter capture. Use `--simulation-model legacy` to return to the original 60 ms simulator. The two models use the same measurement pipeline.

| What varies | How it is simulated |
| --- | --- |
| Liver stiffness and tissue texture | Nominal stiffness from roughly 3 to 40 kPa in the physiological training sweep. The liver is either uniform or has correlated depth variation in stiffness, a localized stiff or soft region, and variable scatterer strength. These values are engineering test settings. |
| Skin-to-liver distance | Skin 1–3 mm, subcutaneous fat 3–30 mm, muscle 5–13 mm. Each layer has a separate sound speed and attenuation. Superficial tissue and the capsule contribute echoes and can enter the same depth window as liver echoes. |
| Liver acoustic properties | Variable liver sound speed and attenuation. The sampled fat-related acoustic setting raises attenuation and lowers sound speed but does not set stiffness or assign a steatosis grade. |
| Mechanical propagation | Liver density 1,010–1,080 kg/m³, a viscous loss tangent of 0.10–0.65 at 50 Hz, frequency-dependent shear speed and loss, geometric spreading, initial motion amplitude 20–65 μm, and an axial wave angle up to 18° either way. Source delay and trigger offset vary. |
| Anatomy and vessels | Procedural tissue with optional oblique vessels, weak interiors, wall echoes, and flowing scatterers. Standard simulated vessel diameters are 1.6–5 mm and forced crossings are 8–16 mm. An IRCAD case supplies real liver and venous geometry in a selected window. The imported masks carry no mechanical properties or blood-flow measurements. |
| Body motion | Respiratory and cardiac bulk motion have variable amplitude, rate, and starting phase. The motion preset adds faster movement and a transient probe slip. |
| Artifacts and receiver effects | Variable additive noise, depth-dependent attenuation, shadow beyond an obstruction, poor contact, local echo dropout, delayed echoes, and clipping. Some physiological training scans combine two artifacts. |
| Device settings | Nominal single-element 5 MHz 5P6 approximation, 6 mm aperture, assumed bandwidth, 50 Hz excitation, 60 MS/s RF sampling, and a planned 3,000 Hz line rate. Custom rates can be used to test timing and depth conversion. |

The new model computes a 50 Hz phase-speed reference along the physical liver portion of the measurement window. The estimator sees the synthetic RF and nominal acquisition parameters. The simulated wall thickness, anatomy and true stiffness are used to generate and score captures. A simulation's JSON metadata records which conditions it used.

The propagation model is a depth-varying viscoelastic approximation with a layered ultrasound travel-time calculation and single-scattering RF. Detailed 3D reflections and refraction at layer boundaries, organ mechanics around vessels, true intercostal beam geometry, patient physiology, and the measured response of this device are outside that model. Treat its ranges as simulation inputs until verified on phantoms or independent measurements. [Human liver dispersion study](https://pubmed.ncbi.nlm.nih.gov/35195086/) and [WFUMB liver fat guidance](https://www.umbjournal.org/article/S0301-5629%2824%2900143-1/fulltext).

```powershell
python hosa_ml.py simulate liver.npz --stiffness-kpa 12 --artifact large-vessel --also-artifact attenuation
python benchmark_simulation.py data/benchmarks/three-hour --hours 3 --train-scans 72 --ircad-case data/anatomy/ircad-case-05.zip
```

The timed benchmark tests a newly trained candidate, the original ML weights, and the robust waveform fit on the same held-out captures. It writes each result to `held_out.jsonl` and updates `summary.json` with counts, retakes, errors among accepted readings, and accepted readings outside 2 kPa. The candidate weights are written to the run folder.

For a scan using segmented anatomy, obtain an original [3D-IRCADb-01 case ZIP](https://www.ircad.fr/research-and-development/data-sets/liver-segmentation-3d-ircadb-01/) and pass it to `simulate` with `--ircad-case path-to-case.zip`. The CT masks supply the anatomy. The simulator supplies the stiffness and motion.

The current benchmark compares simulation errors and retakes across unweighted, robust, and learned fits. Device calibration and validation require physical measurements.

The default measurement fits the full motion waveform with learned depth weights. Choose `--method waveform` to run the full waveform fit with robust weights and no model file, or `--method ml` for the older learned phase-only fit.

The experimental `--method spectral` estimates the speed at the mechanical drive frequency using several motion frequencies and a short depth window to track RF motion. `--method spectral-point` uses single-depth tracking for comparison. The `spectral-consensus` and `spectral-multilag` variants test additional agreement and two-pulse tracking, respectively. The experimental `hybrid` checks marginal spectral readings against the learned waveform speed. See [Computational studies](RESEARCH.md) for the paired benchmarks and research directions.

The waveform and hybrid methods use the project's 50 Hz mechanical drive. Spectral methods also read `drive_hz` from a capture or take an explicit `--drive-hz` setting. Match any phantom calibration to the acquisition and drive frequency used to obtain it.

For an example based on published clinical transient elastography, run `python hosa_ml.py liver-research --published-demo`. The report shows stiffness patterns associated with compensated advanced chronic liver disease and the existing possible portal hypertension flag. These clinical thresholds are for the research command. HOSA capture reports provide stiffness, retake reasons, and changes from baseline. For longitudinal comparisons, save `measure --quality-report` for each visit and give `trend` the reports in visit order. It checks available measurement settings across visits. Older and result-only files remain readable, with fewer settings available to compare. [Research methods and limitations](RESEARCH.md)

## Signal quality

The RF checks use echo strength, pulse-to-pulse coherence, and flat-topped peaks from clipping. Depths that fail these checks are excluded before fitting. The trained model also uses echo strength and coherence alongside the existing 50 Hz motion and phase features to weight the remaining depths. The estimator returns `retake` without a stiffness value when the surviving depths have poor coverage or the default waveform and phase fits disagree.

| What can affect the reading | How the prototype handles it |
| --- | --- |
| Large vessel or bile duct in the sampled tissue | The simulator can force an 8–16 mm vessel across the beam, including weak echoes from the lumen, wall echoes, and motion inside the vessel. In measurements, poor echo tracking can exclude affected depths. If an independent image identifies a vessel or duct, pass its depth interval to `--exclude-depth-mm` or move to a clear window. Single-line RF gives no reliable anatomical identification. |
| Rib, lung, or gas shadow | A simulated shadow weakens echoes beyond an obstruction. The quality checks remove weak or decorrelated depths and can reject a scan with too little usable tissue. |
| Deep targets and attenuation through fat or other tissue | Simulated depth-dependent loss exposes the model to fading echoes. RF quality features reduce reliance on weak deeper echoes. |
| Poor gel contact or probe lift | The simulator weakens the echo and adds a temporary dropout. The quality checks look for poor echo tracking and may request a retake. |
| Breathing, pulse, or hand movement | The simulator adds bulk motion and probe slip. The estimator uses slow-motion filtering, 50 Hz consistency, and agreement across depth. Motion that resembles the expected wave can still bias a result. |
| Receiver noise or excess gain | Training varies the noise level and includes receiver clipping. Repeated RF extrema help flag clipped depth bins. Gain should be checked during acquisition. |
| Reverberation, probe angle, or pressure | A simplified delayed echo tests reverberation. A consistent echo artifact, misalignment, or compression can pass the signal checks. Control angle and pressure in the capture setup and compare repeated measurements. |
| Incorrect trigger timing or line rate | `prf` must describe the actual effective line rate of the capture. With measured `pulse_time_s` timestamps in the NPZ, the estimator checks pulse spacing and requests a retake if it differs from the stated interval by more than 5%. The planned 3,000 Hz is a simulation setting. |
| Inflammation, congestion, cholestasis, or a recent meal | These can change the measured stiffness even when echo quality is good. The signal-quality model has no clinical inputs for distinguishing those effects from fibrosis. |

```powershell
python hosa_ml.py simulate vessel.npz --stiffness-kpa 12 --artifact large-vessel
python hosa_ml.py train --samples 48
python hosa_ml.py measure vessel.npz
python hosa_ml.py measure liver.npz --exclude-depth-mm 40 49
```

Older model files still run with their original features and the new RF checks. Retraining adds the two RF features to the learned weights. The benchmark reports retakes and error by simulated artifact for the waveform methods. The artifact severity ranges and quality thresholds are prototype settings. Check them against known-stiffness phantoms and captures from the actual probe before relying on them.

In the 48-scan simulation run, the learned waveform fit was within 2 kPa on 2 of the 12 held-out scans, requested 8 retakes, and had a mean absolute error of 3.69 kPa across the 4 reported readings. The waveform fit with robust weights also had 2 scans within 2 kPa, requested 7 retakes, and had a mean absolute error of 9.60 kPa across the 5 reported readings. The error averages cover different sets of scans.

References: [SRU liver elastography consensus](https://pubs.rsna.org/doi/full/10.1148/radiol.2020192437) and [WFUMB liver ultrasound guidance](https://www.umbjournal.org/article/S0301-5629%2824%2900142-X/fulltext).
