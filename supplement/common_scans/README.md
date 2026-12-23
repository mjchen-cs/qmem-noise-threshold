# Supplementary numerical scans (not part of the proof)
Write-up: supp_scans.tex / supp_scans.pdf, figure fig_supp_scans.pdf (make_figs.py).
- repcode_classes.py   closed-form syndrome classes of the m-qubit repetition code (self-test vs brute force, m=5)
- scan_repcodes.py     per-site bound B = min(relaxed, Petz); channel sampler
- scan_repcodes2.py    max(B-1) for m=3,5,7,9 (1500 channels x 3 axes x 480 r)   -> scan_repcodes.json
- scan_repcodes3.py    distribution of min_r (1-B)/(1-r^2)                         -> scan_repcodes_dist.json
- stab_classes.py, scan_stab.py   [[5,1,3]] and [[7,1,3]] codes                     -> scan_stab.json
- scan_nonaligned.py N n          non-aligned Schmidt axis, m=3 memory, n=1 or 2 sites (resumable) -> scan_nonaligned_n{n}.jsonl
  (python scan_nonaligned.py 41 1 ; python scan_nonaligned.py 11 2 ; about 1 h each on one core)
- d1_concat.py, collective.py, collective_fast.py, warmstart_lib.py  helpers (classes, sector states, Riemannian ascent)
K_c values of scan_nonaligned.py are lower bounds from multi-start optimization over rank-one projective measurements.
- gen_blocks.py, block_model.py, gen_test.py  block model of a code site after the syndrome and parity refinement; used by figures/nc_v5/gain_data.py
- q513_*.py  numerical exploration of the [[5,1,3]] code that preceded the proof in threshold_proof/ (not part of the proof)
