# Data

The raw data are deposited on Figshare: https://figshare.com/s/113a67455bf9eacda354 . Download them into this
folder (or set the environment variable `DATA_DIR`). Every experiment folder contains

* `manifest.json` – qubit layout (`layout.physical`, `system`, `m0`, `syndrome3`), and one record per circuit
  (`key`, letters `P` per site, `meta.policy` = memory and noise setting, `meta.active` = sites in use);
* `raw.json` – outcome counts per circuit (`counts`: outcome index → count, logical qubit 0 = most significant bit)
  and the cloud job identifier;
* `jobs.json` – job identifiers, submission and completion times.

| Folder | Content | Used in |
|---|---|---|
| `MS_origin_pairs_raw` | 9 Bell pairs, a = 1.00, 0.40, 0.56, 0.64, 0.72, 0.80, 0.88; 4,000 circuits × 40 shots each; raw counts | Fig. 3 |
| `MS_origin_pairs` | the same with the platform's readout correction (amend) | Supplementary S9 |
| `MS_origin_code_raw` | chain 111-120-129-138, bare and rep3, a = 1.00, 0.48–0.80; 3,000 circuits per setting | Supplementary Fig. S20 (run 1) |
| `RO_origin_ro` | readout calibration for run 1 | Supplementary Fig. S20 (run 1) |
| `MS_origin_code_ro` | same chain, a = 1.00, 0.52–0.64, 4,000 circuits per setting, interleaved readout calibration | Supplementary Fig. S20 (run 2) |
| `MS_origin_pilotch` | nine pairs, second day: pilot (a = 1.00, 0.28; eta = 0.62, 0.78), 400 circuits | site check |
| `MS_origin_phase` | nine pairs, second day: threshold scan, dephasing a = 0.20–0.34 and depolarizing eta = 0.55–0.94, 4,000 circuits per setting | Supplementary Fig. S19, Supplementary S16 |
| `MS_origin_codepilot` | coding chain, second day: pilot | chain check |
| `MS_origin_bias`, `MS_origin_bias2` | coding chain, second day: bias scans (t, t, lambda_z), lambda_z = 0.95, 0.90 and 1.00, 0.98; 4,000 circuits per setting, interleaved readout calibration | Supplementary Fig. S15, Section S16 |
| `mcm_test_20261119_0058.json` | mid-circuit measurement test (rejected by the cloud service) | Supplementary S9 |
| `RSP_origin` | second qubit set (system 119), unencoded / rep3 / rep5 memories, a = 0.40–0.80; 1,800 circuits × 10 shots per setting; platform readout correction (single-site quantities only) | Supplementary S14 |
| `MS_summary_*.json`, `MSI_summary_origin_iso.json`, `RSP_summary_origin.json`, `*_mitigate.json` | analysis summaries (outputs of `hardware/analyze.py`, `hardware/mitigate.py`) | figures, Supplementary S11–S15 |
| `MS_origin_scr0`–`34`, `MS_origin_scrp0`–`6` | site screening of 104 chains and 86 pairs | Methods, S9 |
| `MS_origin_pilot`, `MS_origin_cal`, `MS_origin_ref`, `MSI_origin_iso`, `MS_origin_par5` | diagnosis of sites selected from calibration data | S9, S15 |
| `chip.json` | calibration snapshot of the processor | site screening |
| `screen_*.json` | screening groups and results | Methods |
| `zgate_test_*.json`, `codez_test_*.json`, `cancel_test_*.json` | compilation control tests | S9 |

Experiments were run on the Wukong 180 superconducting processor (Origin Quantum) on 17–19 November and 20–21 December 2026,
and on the IBM Heron processor ibm_kingston on 23 December 2026.

## December 2026 experiments

| Folder | Content | Used in |
|---|---|---|
| `IDLE_origin_p1_c3` | Wukong 180, 30 single qubits, twirled echo trains N = 0–256 (440 of 540 circuits × 200 shots); `lambda.json` = letter factors | Supplementary Fig. S18 |
| `MS_origin_life` | Wukong 180, 9 Bell pairs stored under N = 0, 32, ..., 256 echo pairs, 2,000 circuits × 40 shots per N (13,950 returned) | Fig. 4d |
| `MS_summary_origin_life.json` | analysis summary of `MS_origin_life` (`hardware/analyze.py --mode origin_life`) | Fig. 4d |
| `IDLE_origin_p1_mem`, `IDLE_origin_p1_sys` | Wukong 180 after maintenance (23 December), idle characterization of the 18 qubits | Supplementary Section S20 |
| `IBM_ibm_kingston_life` | ibm_kingston, 16 Bell pairs, 8 storage times (10.05 us echo blocks), 100 frames × 32 shots | Fig. 4b,c; predictions in Fig. 5c |
| `IBM_ibm_kingston_life4` | first 12 pairs, 6 storage times (4.16 us echo blocks) | predictions in Fig. 5d |
| `IBM_ibm_kingston_a2_n12`, `IBM_ibm_kingston_a2_n16` | identification, n = 12 (no storage) and n = 16 (storage 0, 30.15, 60.3 us), 10 hidden operators × 512 one-shot uses | Fig. 5b,c, main text |
| `IBM_ibm_kingston_a2_n12_t4`, `_t8`, `_t12` | identification, n = 12, storage 4.16, 8.32, 12.48 us, pools of 2,048 or 4,096 uses | Fig. 5d |
| `IBM_ibm_kingston_loss` | ibm_kingston, 16 Bell pairs with injected loss 0, 0.3, 0.45, 0.5, 0.55, 0.6, 0.7 of the memory qubits; 2,000 circuits × 32 shots each, interleaved; loss probability and loss record of every circuit in `manifest.json` (`meta.eps`, `meta.lost`); `loss_compact.npz` = the same data, bit-packed | Fig. 2 |
| `IBM_ibm_kingston_pilot`, `IBM_ibm_kingston_pilot_a2` | pilot jobs (4 pairs) | cost and pipeline check |

IBM folders contain `manifest.json` (pairs, parameter rows = Pauli frames or channel uses, hidden operators via their seed,
`store_actual_us` for runs after the timing fix), `raw.json` (outcome bits per parameter row and shot, classical bit k =
column k), `jobs.json` and, after analysis, `summary.json`. The calibration snapshot used to choose the pairs is
`hardware/ibm_calib/ibm_kingston_20261223T0603Z.json`.
