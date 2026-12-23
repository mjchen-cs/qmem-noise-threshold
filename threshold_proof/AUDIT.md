# Audit summary

Machine: Linux-6.18.44-fc-v3140-x86_64-with-glibc2.39, Python 3.13.18, 2 processes. Total wall time 1042 s.

xcorner_sym.pkl regenerated from xcorner_sym.py: identical to the shipped file (sha256 955963e10156aa51...).

| module | boxes visited | leaves certified | leaves discarded | uncertified | coverage exact | min margin | runtime (s) | status |
|---|---|---|---|---|---|---|---|---|
| certify_povm | - | - | - | - | - | 6.480e-06 | 7.6 | PASSED |
| ia_lemma_case1 | 24505 | 18379 | 0 | 0 | True | 1.553e-04 | 18.0 | PASSED |
| ia_lemma_case2 | 1217 | 913 | 0 | 0 | True | 3.372e-04 | 1.2 | PASSED |
| ineq1_main_axis_x | 4376854 | 1157912 | 1026160 | 0 | True | 7.136e-09 | 49.5 | PASSED |
| ineq1_main_axis_y | 7184646 | 1890421 | 1697547 | 0 | True | 4.761e-09 | 97.4 | PASSED |
| ineq1_main_axis_y_negative_control | 6269203 | 1156276 | 661464 | 1287688 | True | 5.823e-09 | 47.0 | CONTROL OK (uncertified leaves found, as expected) |
| ineq1_main_axis_z | 6680876 | 1762379 | 1573704 | 0 | True | 7.839e-09 | 57.5 | PASSED |
| ineq1_r0_proof | - | - | - | - | - | - | 0.2 | PASSED |
| ineq1_xcorner_axis_x | 367301 | 171043 | 12608 | 0 | True | 7.330e-07 | 110.5 | PASSED |
| ineq1_xcorner_axis_y | 67337 | 24489 | 9180 | 0 | True | 4.383e-06 | 5.8 | PASSED |
| ineq1_xcorner_axis_z | 67033 | 23280 | 10237 | 0 | True | 2.976e-06 | 4.4 | PASSED |
| ineq1_zcorner_axis_x | 29217 | 12658 | 1951 | 0 | True | 7.447e-06 | 0.8 | PASSED |
| ineq1_zcorner_axis_y | 27691 | 12093 | 1753 | 0 | True | 1.270e-05 | 0.7 | PASSED |
| ineq1_zcorner_axis_z | 91703 | 41145 | 4707 | 0 | True | 3.873e-05 | 2.4 | PASSED |
| ineq2_main_axis_x | 4701627 | 1618010 | 731729 | 0 | True | 4.407e-09 | 176.3 | PASSED |
| ineq2_main_axis_y | 1281196 | 453475 | 186353 | 0 | True | 4.930e-08 | 43.4 | PASSED |
| ineq2_main_axis_y_negative_control | 8594418 | 697902 | 424849 | 3173688 | True | 6.039e-09 | 177.4 | CONTROL OK (uncertified leaves found, as expected) |
| ineq2_main_axis_z | 2634877 | 1142512 | 173140 | 0 | True | 3.202e-09 | 104.5 | PASSED |
| ineq2_xcorner_lemma | 12453 | 4310 | 1917 | 0 | True | 1.291e-05 | 2.4 | PASSED |
| ineq2_zcorner_lemma | 40447 | 15553 | 4671 | 0 | True | 1.633e-04 | 0.9 | PASSED |
| q513_kcode_corner_P1 | 1 | 1 | 0 | 0 | True | 8.592e-04 | 0.0 | PASSED |
| q513_kcode_corner_P2 | 265 | 100 | 33 | 0 | True | 2.693e-06 | 2.3 | PASSED |
| q513_kcode_corner_P3 | 55 | 28 | 0 | 0 | True | 4.580e-07 | 0.6 | PASSED |
| q513_kcode_main | 19015 | 5663 | 3845 | 0 | True | 1.367e-05 | 4.2 | PASSED |
| q513_symmetry_check | - | - | - | - | - | - | 24.8 | PASSED |
| sympy_crosscheck | - | - | - | - | - | - | 3.6 | PASSED |

Per-module details (domain, precision, closure rules, margins per rule): audit/<module>.json. Full console output: audit/run_log.txt.
