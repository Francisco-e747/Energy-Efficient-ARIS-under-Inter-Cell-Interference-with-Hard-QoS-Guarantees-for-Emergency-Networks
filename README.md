# Results of the ARIS EE study

Produced by `run_all.py` (code: `aris_dao.py`). Every folder is one experiment; `INDEX.md` lists purpose, status and the exact command; `SUMMARY.txt` holds the key numbers of all of them in one place.

Inside a folder: `results_<config>.csv` (mean and 95% CI over Monte-Carlo drops), `paired_<config>.csv` (D-AO gain over each method on the SAME drops), `fig*.png`, `params_<config>.json` and `params_table_<config>.tex` (full setup, algorithm switches and command line), `console.txt` (everything the run printed).

Notes: Emin is a QoS-limited operating point (minimum energy for the required rate), so its EE does not depend on P_max by construction. Timing columns of the sweeps are measured under parallel load and are indicative only; the isolated measurement is in `23_complexity`.
