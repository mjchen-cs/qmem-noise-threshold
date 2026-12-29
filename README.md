# Quantum learning survives any memory loss short of total

Code for the paper *Quantum learning survives any memory loss short of total* (earlier versions: *Noise threshold for learning with
quantum memory*): learning with a lossy memory (an exponential advantage at every loss below one, exact end points for stabilizer codes and
for blocks of system qubits), theory and numerics for the threshold
$\lambda_X^2+\lambda_Y^2+\lambda_Z^2=1$, the computer-assisted proof for
common measurements on coherent code memories, the experiments on the Wukong 180 (Origin Quantum) and ibm_kingston (IBM)
superconducting processors, their analysis, and the figures. Raw data: https://figshare.com/s/113a67455bf9eacda354 (see [`data/README.md`](data/README.md)).

```
git clone https://github.com/mjchen-cs/qmem-noise-threshold.git
```

```
pip install -r requirements.txt
```

## Theory (`theory/`)

| Script | Paper | What it does |
|---|---|---|
| `kfunction.py` | Methods, Supp. S5–S6 | $K$ from its definition, the reduction formula $K(W)$ and the closed form for one memory qubit; cross-checks them |
| `maximize_K.py` | Supp. S8 | maximizes $K$ over all $m$-qubit memory marginals, e.g. `python maximize_K.py 4 0.577,0.577,0.577 2` |
| `stabilizer_K.py` | Supp. S7 | classical formula $K=2^k2^{-H_2(L\mid E)}$ for stabilizer-code memories, checked against the general formula |
| `stabilizer_scan.py` | Supp. S8 | random stabilizer codes, `python stabilizer_scan.py 7` (300 codes) |
| `stabilizer_depolarizing.py` | Supp. S7 | depolarizing noise at $1/\sqrt3$: averaged versus syndrome-conditioned values |
| `code_thresholds.py` | Supp. S4 | Walsh-Hadamard evaluation of coded memories (used by the next script) |
| `code_thresholds_uniform.py` | Supp. Fig. S16b, Supp. S4 | per-site factor $\mu_{\rm soft}$ and thresholds of coded memories for a uniformly drawn Pauli operator; writes `code_thresholds_uniform.json` |
| `memory_factor.py` | Fig. 3, Supp. Fig. S20 | exact per-site factors of the hardware protocols (Bell pair, repetition code) on an ideal processor |

### Learning at any loss (`theory/any_loss/`, Supp. S24)

| Script | What it does |
|---|---|
| `one_excitation.py` | probe with one excitation shared by many memory qubits (Theorems 1 and 2b): density matrices against the closed formula, the limit of large memories, the heralded protocol and its memory overhead (Supp. Table S23) |
| `optimize_Kc.py` | joint numerical optimization of probe and measurement for the common-measurement quantity at the end points; needs `jax` |
| `operational_checks.py` | Lemma S24.1 and the Bhattacharyya bound behind Theorem S24.2 on random states and measurements |
| `clifford_bell.py` | Bell pairs with a random Clifford operation against a fixed frame, maximum-likelihood identification (Supp. Table S22); needs `stim` |

### End of storage and stabilizer codes under loss (`theory/beyond_storage/`, Supp. S21)

| Script | What it does |
|---|---|
| `check.py` | condition for zero capacity (antidegradable Pauli channels) against a semidefinite program; needs `cvxpy` |
| `erasure.py` | loss: growth rates of Bell pairs and random codes; enumeration of $K$ at loss 2/3 over random stabilizer codes |
| `loss_induction.py` | loss, all stabilizer codes (Theorem S21.2): counting formula against density matrices, the one-step inequality, its six local cases, different loss probabilities |
| `conv1.py` | loss 2/3: $K$ from logical operators supported on the kept qubits, cleaning lemma, three-colouring bound for one logical qubit |

## Hardware (`hardware/`)

Origin Quantum scripts require `pyqpanda3` and an Origin Quantum API key in the environment variable `ORIGIN_API_KEY`
(never written to disk). Every command also runs offline with `--mode dryrun` (exact simulation plus readout flips).

| Script | What it does |
|---|---|
| `circuits.py` | gate lists, exact simulator, memory encoders, native compilation (RPhi pulses, virtual Z through CZ), pyqpanda3 translation |
| `cloud.py` | cloud back end (cloud optimization and server-side readout correction off by default) and dry-run back end |
| `run.py` | experiments: `MS` (all sites at once), `MSI` (one site at a time), `RO` (readout calibration); resumable |
| `screen.py` | empirical screening of chains and pairs |
| `analyze.py` | per-site factors $\nu_j$, factorization ratio $R_w$ and joint quantities with bootstrap intervals; frame alignment from the interleaved noiseless circuits |
| `analyze_uniform.py` | as `analyze.py`, with the joint advantage $\log_2A_w$ for a uniformly drawn Pauli operator (per-site factor $\mu_j=\nu_j^{3/4}$); option `--pols` runs selected settings |
| `mitigate.py` | per-site factors with and without linear tensor-product readout mitigation |
| `drift.py` | common-mode drift check across submission batches |
| `run.py --idle` | lifetime scan on Wukong 180: twirled trains of N echo pairs on both qubits of every pair (Fig. 4d); `--nowait`, `--drop` collect finished jobs and resubmit hung ones |
| `idle_char.py` | idle channel of single qubits under twirled echo trains (Supplementary Section S20) |
| `ident.py` | identification of a hidden Pauli operator with one-shot uses on Wukong 180 (Bell and memoryless product protocols; decoder by Walsh-Hadamard transform) |
| `ibm_compare.py` | read-only comparison of IBM back ends and selection of Bell pairs with no coupler between pairs (writes `ibm_calib/`); uses no processor time |
| `ibm_run.py` | IBM experiments with Qiskit Runtime (SamplerV2, job mode): `life` (lifetime of 16 Bell pairs, Fig. 4b,c), `a2` (identification, Fig. 5), `pilot`, `collect`, `analyze`, `ledger`; per-job time cap and a local ledger that refuses submissions beyond a budget; `--dry` runs a local simulation. Decoders: Walsh-Hadamard transform for n <= 12, exact split-half search for n = 16 |
| `ibm_run.py loss`, `analyze_loss.py` | loss experiment (Fig. 2): injected, recorded loss of the memory qubits; analysis and parameter-free prediction |
| `ibm_predict.py` | zero-parameter prediction of the identification success from the letter factors of a lifetime run (Fig. 5) |
| `compile_tests/` | compilation control tests (cloud optimization, single-$Z$ test, gate cancellation) |

Reproducing the analysis from the deposited data:

```
cd hardware
python analyze_uniform.py --step MS --mode origin_pairs_raw --B 2000   # Fig. 3 (writes MS_summaryU_origin_pairs_raw.json)
python analyze_uniform.py --step MS --mode origin_phase --B 2000       # Supp. Fig. S19
python drift.py    --mode origin_pairs_raw
python mitigate.py --run MS_origin_code_raw --ro RO_origin_ro        # Supp. Fig. S20, first day, run 1
python mitigate.py --run MS_origin_code_ro                           # Supp. Fig. S20, first day, run 2 (interleaved readout calibration)
python screen.py   --size 2 --collect --qmin 0.7                     # site selection
```

IBM runs (credentials only from the environment: `QISKIT_IBM_TOKEN`, optional `QISKIT_IBM_INSTANCE`):

```
python ibm_compare.py                                                    # choose back end and Bell pairs (no processor time)
python ibm_run.py life --backend ibm_kingston --pairs 16 --times 0,5,10,15,20,30,45,70 --tau 5 --circ 100 --shots 32
python ibm_run.py a2   --backend ibm_kingston --n 12 --store 0 --nP 10 --pool 512
python ibm_run.py a2   --backend ibm_kingston --n 16 --store 0,15,30 --nP 10 --pool 512
python ibm_run.py life --backend ibm_kingston --pairs 12 --times 0,4,8,12,16,24 --tau 4 --circ 100 --shots 32 --tag life4
python ibm_run.py a2   --backend ibm_kingston --n 12 --store 4 --tau 4 --nP 10 --pool 2048 --tag a2_n12_t4   # also 8, 12 (pool 4096)
python ibm_run.py loss --backend ibm_kingston --pairs 16 --circ 2000 --shots 32 --cap_s 600   # about 2.4 min
python ibm_run.py collect --backend ibm_kingston
python analyze_loss.py
python ibm_run.py analyze --tag life
python ibm_run.py analyze --tag a2_n16 --Ns 128,256,512 --only_store 0
```

Note on storage times: the runs `life`, `a2_n12` and `a2_n16` of 23 December 2026 were taken with an earlier version of
`ibm_run.py` whose echo block was twice the requested `--tau`; their actual storage times are 10.05 us per block
(requested 5, 10, 15, ... us correspond to 10.05, 20.1, 30.15, ... us). The current version uses blocks of length `--tau`
and records the actual time (`store_actual_us`) in every manifest; `ibm_predict.py` and the figure scripts convert the
older runs.

Repeating the main experiment (about 450 s of processor time):

```
python run.py --fetch_chip
python run.py --step MS --mode origin --paths 94-104,92-102,119-128,131-141,129-139,112-121,79-88,40-49,105-114 \
              --kinds bare --a 1.00,0.40,0.56,0.64,0.72,0.80,0.88 --circ 4000 --shots 40 --tag _pairs_raw
```

## Figures (`figures/`)

All five main-text figures and Supplementary Figs. S19-S23 are drawn by `figures/main/`:

```
cd figures/main
python all.py        # writes fig1.pdf ... fig5.pdf and sfigS19.pdf ... sfigS23.pdf; needs rsvg-convert, pdflatex and poppler (pdfinfo, pdftoppm)
```

The script names (`f5`, `p5.pdf`, ...) keep an earlier numbering; `all.py` maps it to the published one. `numbers/` holds the plotted numbers, so no raw data are needed. They are produced by

| Numbers | Source |
|---|---|
| Fig. 1 (`fig1_rates.json`) | `fig1bcd.py` |
| Supp. Figs. S21-S23 (`newton_*.json`, `relay.json`, `scan_repcodes_dist.json`, `gain.json`) | `figures/nc_v5/newton_hierarchy.py`, `newton_vs_r.py`, `relay_data.py`, `gain_data.py`, `supplement/common_scans/scan_repcodes3.py`, `figures/main/newton_fine.py` |
| Fig. 3, Supp. Figs. S19, S20 (`MS_*.json`, `fig3_numbers.json`, `fig4_numbers.json`, `site_G.json`, `rob.json`, `sim_astar.json`, `dp_byw.json`) | `hardware/analyze_uniform.py`, `hardware/mitigate.py`, `figures/nc/`, `supplement/supp_compute.py`, `supp_simulate.py` |
| Fig. 4 (`IBM_life_summary.json`, `MS_summary_origin_life.json`) | `hardware/ibm_run.py analyze`, `hardware/analyze.py` |
| Fig. 5 (`scores.json`, `fig9_rates.py`) | `figures/main/scores.py`, `hardware/ibm_run.py analyze` |
| Fig. 2 (`loss.json`) | `hardware/analyze_loss.py` |

`figures/nc/` and `figures/nc_v5/make_*.py` draw earlier layouts of the same data.

Scripts that need raw data read them from `DATA_DIR` (default `data/`). Supplementary figures: `ed1_kmax.py`, `ed2_stabilizer.py`
(Supplementary Figs. S1, S2), `ed_hardware.py` (S3 to S6 and S9), `fig3_code.py`, `sfig_frame.py`,
`../supplement/supp_figures.py`, `figures/nc/nc_fig5.py` and `nc_fig6.py` (Supplementary Figs. S15 and S16),
`supplement/common_scans/make_figs.py` (S17), `figures/nc_v5/make_figS_idle.py` (S18). Older scripts in `figures/`
(`fig1_threshold.py`, `fig2_scaling.py`, `fig3_phase.py`, `fig4_bias.py`, `ed3_codes.py`) are kept for reference only.

## Computer-assisted proof (`threshold_proof/`)

Interval-arithmetic proof of the theorem for common measurements on the three-qubit bit-flip code and of the five-qubit-code
case (Supplementary Section S18). `python run_all.py` runs every module with audits (exact coverage of the domain by closed
boxes, smallest certified margin per closure rule, negative controls that must fail) and writes `AUDIT.md`; see
`threshold_proof/README.md`. Exact package versions are in `threshold_proof/requirements.txt`.

## Supplementary numerics (`supplement/`)

* `supplement/common_scans/`: numerical scans beyond the theorem (repetition codes m = 3-9, [[5,1,3]] and [[7,1,3]], rotated
  probes), helper modules used by the figure scripts (Supplementary Section S19; see its README).
* `supplement/proof_css/css_d1_certificate.py`: exact certificate of the CSS lemma for one syndrome bit (Supplementary
  Section S7, Proposition S7.2): non-negative Bernstein coefficients and the closed form.

## License

MIT (see `LICENSE`).
