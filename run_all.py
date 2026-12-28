#!/usr/bin/env python3
"""
run_all.py -- ONE command that runs every experiment of the study and keeps the outputs organised.

    python run_all.py --root results_final30 --workers 8              # full run, 30 trials everywhere
    python run_all.py --root results_quick --workers 2 --quick        # smoke test of the whole pipeline (minutes)
    python run_all.py --root results_final30 --only 01,02,05          # only some experiments (number prefix or name part)
    python run_all.py --root results_final30 --dry-run                # print the plan and the exact commands, run nothing

Output layout (inside --root):
    README.md      what each folder contains and which reviewer comment it answers
    INDEX.md       table of every experiment: status, minutes, exact command
    SUMMARY.txt    ONE file with the key tables of every experiment (paste this to get the results discussed)
    NN_name/       results_*.csv, paired_*.csv, figures, params_*.json, params_table_*.tex, console.txt
Safe to interrupt: a finished experiment gets DONE.json and is skipped on the next run (use --force to redo it).
Every console output (including the studies that only print, such as --verify and --exhaustive) is saved as console.txt.
"""
import argparse, csv, glob, json, os, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ARIS = os.path.join(HERE, 'aris_dao.py')
REQUIRED_VERSION = 'aris_dao 2026-final-5'


# ----------------------------------------------------------------------------- plan
def make_plan(quick):
    if quick:
        MAIN = ['16,8,64', '8,8,64']; SMALL = MAIN; CELLS = ['16,12,64,2', '16,12,64,6']
        PM = ['10', '30']; PM2 = ['10', '30']; PMNOISE = ['30', '50']
        STUDY = '16,8,64'; TRAJ = '16,8,64'; TR = ['50', '80']; TH = ['40', '60']
    else:
        MAIN = ['16,16,256', '16,16,128', '8,8,128']; SMALL = ['16,16,128', '8,8,128']
        CELLS = ['16,12,128,2', '16,12,128,3', '16,12,128,4', '16,12,128,6']
        PM = ['-10', '0', '10', '20', '30', '50']; PM2 = ['10', '30']; PMNOISE = ['10', '20', '30', '40', '50']
        STUDY = '16,16,128'; TRAJ = '16,16,256'
        TR = ['30', '50', '80', '120', '160']; TH = ['20', '40', '60', '80', '100', '120']
    TUNED = ['--sodpa_phase', 'adam', '--sodpa_dp', 'exact']
    ALL_M = ['D-AO', '2S-SODPA*', '2S-SODPA*(EEpow)', 'AA-ARIS*', '2S-SODPA(noCCI)', 'Emin',
             'D-AO(noCCI-phase)', 'D-AO(noCCI-power)', 'Static-ARIS']
    LIT_M = ['D-AO', '2S-SODPA*', '2S-SODPA*(EEpow)', 'AA-ARIS*', '2S-SODPA(noCCI)']
    CMP3 = ['D-AO', '2S-SODPA*(EEpow)', '2S-SODPA(noCCI)']
    HW3 = ['D-AO', 'AA-ARIS', 'Static-ARIS']
    E = []

    def add(num, name, phase, kind, purpose, args, trials='main'):
        E.append(dict(name=f'{num:02d}_{name}', phase=phase, kind=kind, purpose=purpose, args=args, trials=trials))

    # phase 0: environment check
    add(0, 'selftest', '0', 'single', 'Environment check and unit tests (lower bound, quantiser, channel dimensions R3#2, DP equivalence)',
        ['--selftest'])
    # phase A: Monte-Carlo sweeps, one after another, each using all workers
    add(1, 'main_tuned', 'A', 'sweep', 'MAIN comparison vs CCI-extended [17] (tuned phase step + exact DP) and ablations (R2#2, editor, R1#2)',
        ['--configs', *MAIN, '--pmax', *PM, '--methods', *ALL_M, *TUNED])
    add(2, 'main_literal', 'A', 'sweep', 'Same comparison vs the LITERAL [17] algorithms (Alg. 1 projection, hull DP)',
        ['--configs', *MAIN, '--pmax', *PM, '--methods', *LIT_M])
    add(3, 'bits1_tuned', 'A', 'sweep', 'Phase resolution: 1 bit (R2#3)',
        ['--bits', '1', '--configs', *SMALL, '--pmax', *PM2, '--methods', *CMP3, *TUNED])
    add(4, 'bits3_tuned', 'A', 'sweep', 'Phase resolution: 3 bits (R2#3)',
        ['--bits', '3', '--configs', *SMALL, '--pmax', *PM2, '--methods', *CMP3, *TUNED])
    add(5, 'cells_tuned', 'A', 'sweep', 'Number of cells M = 2, 3, 4, 6 (cost of co-channel interference)',
        ['--configs', *CELLS, '--pmax', *PM2, '--methods', *CMP3, *TUNED])
    add(6, 'energy_ref17', 'A', 'sweep', "[17]'s energy model (tau*P_d per activation, P_d = 4.8 W): scheduling vs baselines (R2#5, R3#1)",
        ['--energy_model', 'ref17', '--P_d', '4.8', '--configs', SMALL[0], '--pmax', *PM2,
         '--methods', 'D-AO', '2S-SODPA*(EEpow)', 'AA-ARIS*', 'Static-ARIS', *TUNED])
    add(7, 'energy_ref17_tau03', 'A', 'sweep', "[17]'s energy model with tau/dt = 0.3",
        ['--energy_model', 'ref17', '--P_d', '4.8', '--tau_frac', '0.3', '--configs', SMALL[0], '--pmax', *PM2,
         '--methods', 'D-AO', '2S-SODPA*(EEpow)', 'AA-ARIS*', 'Static-ARIS', *TUNED])
    add(8, 'noise_m80dBm', 'A', 'sweep', 'Regime sensitivity: noise -80 dBm (CCI matters little)',
        ['--noise_dBm', '-80', '--configs', SMALL[0], '--pmax', *PMNOISE, '--methods', *CMP3, *TUNED])
    add(9, 'hw_pin_measured', 'A', 'sweep', 'Measured PIN-diode RIS, constant controller (gate 0) (R3#1, arXiv:2211.00323)',
        ['--ris_tech', 'pin', '--gate', '0.0', '--configs', SMALL[0], '--pmax', '30', '--methods', *HW3])
    add(10, 'hw_pin_gate06', 'A', 'sweep', 'Measured PIN-diode RIS, controller 60% gateable (assumption)',
        ['--ris_tech', 'pin', '--gate', '0.6', '--configs', SMALL[0], '--pmax', '30', '--methods', *HW3])
    add(11, 'hw_varactor_Ng1', 'A', 'sweep', 'Measured varactor RIS, one control signal per cell, gate 0.6 (drive circuits dominate)',
        ['--ris_tech', 'varactor', '--Ng', '1', '--gate', '0.6', '--configs', SMALL[0], '--pmax', '30', '--methods', *HW3])
    add(12, 'traj_study', 'A', 'sweepstudy', 'Trajectory sensitivity: radius x altitude, paired vs the default circle (R2#9)',
        ['--traj_study', '--traj_config', TRAJ, '--traj_R', *TR, '--traj_H', *TH], trials='study')
    # phase B: serial studies, run concurrently (one core each)
    S = ['--study_config', STUDY]
    add(13, 'verify', 'B', 'study', 'Monotone EE trace, stationarity, multi-start robustness (R1#1, R2#4, R3#3)', [*S, '--verify', '--pmax', '0', '20', '40'], trials='study')
    add(14, 'exhaustive', 'B', 'study', 'Greedy FPGA schedule vs exhaustive search (R2#5)', ['--exhaustive'], trials='study')
    add(15, 'ctrl_study', 'B', 'study', 'Controller-cost scaling and channel coherence', [*S, '--ctrl_study'], trials='study')
    add(16, 'fpga_study', 'B', 'study', 'Hardware profile x tau/dt scheduling map (R3#1)', [*S, '--fpga_study'], trials='study')
    add(17, 'mission_study', 'B', 'study', 'Hover / slow / fast mission profiles with measured controllers', [*S, '--mission_study'], trials='study')
    add(18, 'emax_study', 'B', 'study', 'Energy budget E_max actually binding: constraint (4g)', [*S, '--emax_study'], trials='study')
    add(19, 'N_study', 'B', 'study', 'Array size N and phase bits', [*S, '--N_study'], trials='study')
    add(20, 'qos_threshold', 'B', 'study', 'QoS feasibility: provably infeasible below / feasible found above (R2#6, editor)', [*S, '--qos_threshold'], trials='study')
    add(21, 'quant_check', 'B', 'study', 'Quantisation mechanism check: rounding vs optimised (R2#3)', [*S, '--quant_check'], trials='study')
    add(22, 'interference_diag', 'B', 'single', 'Interference-limited regime figure (SE saturates with CCI)', ['--diag'])
    # phase C: alone, because timings must not be disturbed by other jobs
    add(23, 'complexity', 'C', 'single', 'Measured complexity per AO iteration vs N, K, T (R2#8)', [*S, '--complexity'])
    # phase A2: MATCHED-PROTOCOL experiments (added in aris_dao 2026-final-2).  Every scheme gets the same treatment:
    #   same relax-and-round phase start, same iteration budget, same continuation, same number of starts.
    MATCH = ['--continuation', 'all', '--baseline_init', 'grad', '--sodpa_max_ao', '20', '--sodpa_tol', '1e-4']
    SINGLE = ['--baseline_init', 'grad', '--sodpa_max_ao', '20', '--sodpa_tol', '1e-4']      # one P_max: continuation cannot act
    SENS_M = ['D-AO', '2S-SODPA*(EEpow)', 'AA-ARIS*', 'Static-ARIS', '2S-SODPA(noCCI)']
    MS_M = ['D-AO', '2S-SODPA*(EEpow)']
    add(30, 'main_tuned_matched', 'A', 'sweep', 'MAIN comparison, matched protocol: continuation, init and budget identical for all schemes (tuned baseline + ablations)',
        ['--configs', *MAIN, '--pmax', *PM, '--methods', *ALL_M, *TUNED, *MATCH])
    add(31, 'main_literal_matched', 'A', 'sweep', 'Same, vs the LITERAL [17] algorithms, matched protocol',
        ['--configs', *MAIN, '--pmax', *PM, '--methods', *LIT_M, *MATCH])
    add(32, 'single30_tuned', 'A', 'sweep', 'Single P_max = 30 dBm (no continuation possible), same init/budget: tuned baseline + ablations',
        ['--configs', *MAIN, '--pmax', '30', '--methods', *ALL_M, *TUNED, *SINGLE])
    add(33, 'single30_literal', 'A', 'sweep', 'Single P_max = 30 dBm, same init/budget: literal [17] algorithms',
        ['--configs', *MAIN, '--pmax', '30', '--methods', *LIT_M, *SINGLE])
    INIT_M = ['D-AO', '2S-SODPA*(EEpow)', 'AA-ARIS*']
    add(34, 'init_dao_rand_base_rand', 'A', 'sweep', 'Init factorial 1/4: D-AO random start, baseline random start',
        ['--configs', *MAIN, '--pmax', '30', '--methods', *INIT_M, *TUNED, '--init', 'random', '--baseline_init', 'random', '--sodpa_max_ao', '20', '--sodpa_tol', '1e-4'])
    add(35, 'init_dao_rand_base_grad', 'A', 'sweep', 'Init factorial 2/4: D-AO random start, baseline relax-and-round start',
        ['--configs', *MAIN, '--pmax', '30', '--methods', *INIT_M, *TUNED, '--init', 'random', '--baseline_init', 'grad', '--sodpa_max_ao', '20', '--sodpa_tol', '1e-4'])
    add(36, 'init_dao_grad_base_rand', 'A', 'sweep', 'Init factorial 3/4: D-AO relax-and-round start, baseline random start (legacy protocol)',
        ['--configs', *MAIN, '--pmax', '30', '--methods', *INIT_M, *TUNED, '--init', 'grad', '--baseline_init', 'random', '--sodpa_max_ao', '20', '--sodpa_tol', '1e-4'])
    add(37, 'init_dao_grad_base_grad', 'A', 'sweep', 'Init factorial 4/4: both relax-and-round (matched)',
        ['--configs', *MAIN, '--pmax', '30', '--methods', *INIT_M, *TUNED, '--init', 'grad', '--baseline_init', 'grad', '--sodpa_max_ao', '20', '--sodpa_tol', '1e-4'])
    for k, (nm, fl) in enumerate([('V4', ['--V', '4']), ('V10', ['--V', '10']), ('V14', ['--V', '14']), ('zeta1', ['--zeta', '1'])]):
        add(38 + k, f'sens_{nm}', 'A', 'sweep', f'Sensitivity ({nm}), matched protocol, one start',
            [*fl, '--configs', *MAIN, '--pmax', '30', '--methods', *SENS_M, *TUNED, *SINGLE])
        add(42 + k, f'ms_{nm}', 'A', 'sweep', f'Sensitivity ({nm}), matched protocol, best of 4 starts for BOTH schemes',
            [*fl, '--configs', *MAIN, '--pmax', '30', '--methods', *MS_M, *TUNED, *SINGLE, '--n_starts', '4'])
    # phase B: serial study
    S0 = ['--study_config', STUDY]
    add(46, 'verify_offenders', 'B', 'study', 'Monotonicity: strict EE decreases vs decreases explained by QoS-shortfall reduction (Prop. 4), with traces',
        [*S0, '--verify', '--pmax', '0', '10', '30'], trials='study')
    # phase A3: the SAME sweeps with NO continuation for any scheme -> the honest per-cap behaviour of each algorithm
    NOCONT = ['--continuation', 'none', '--baseline_init', 'grad', '--sodpa_max_ao', '20', '--sodpa_tol', '1e-4']
    NC_M = ['D-AO', '2S-SODPA*', '2S-SODPA*(EEpow)', 'AA-ARIS*', 'Static-ARIS', '2S-SODPA(noCCI)']
    add(47, 'main_tuned_nocont', 'A', 'sweep', 'P_max sweep, NO continuation for any scheme, same init/budget (tuned baseline)',
        ['--configs', *MAIN, '--pmax', *PM, '--methods', *NC_M, *TUNED, *NOCONT])
    add(48, 'main_literal_nocont', 'A', 'sweep', 'P_max sweep, NO continuation for any scheme, same init/budget (literal [17])',
        ['--configs', *MAIN, '--pmax', *PM, '--methods', '2S-SODPA*', 'D-AO', 'AA-ARIS*', '2S-SODPA(noCCI)', *NOCONT])
    # phase A4: regime studies re-run under the PRIMARY protocol (no continuation for any scheme, same init and budget)
    add(49, 'bits1_primary', 'A', 'sweep', 'Phase resolution 1 bit, primary protocol',
        ['--bits', '1', '--configs', *SMALL, '--pmax', '30', '--methods', *CMP3, *TUNED, *NOCONT])
    add(50, 'bits3_primary', 'A', 'sweep', 'Phase resolution 3 bits, primary protocol',
        ['--bits', '3', '--configs', *SMALL, '--pmax', '30', '--methods', *CMP3, *TUNED, *NOCONT])
    add(51, 'cells_primary', 'A', 'sweep', 'Number of cells M = 2, 3, 4, 6 (K = 12 users in total), primary protocol',
        ['--configs', *CELLS, '--pmax', *PM2, '--methods', *CMP3, *TUNED, *NOCONT])
    add(52, 'noise_primary', 'A', 'sweep', 'Weak-CCI regime: noise -80 dBm, primary protocol',
        ['--noise_dBm', '-80', '--configs', SMALL[0], '--pmax', *PMNOISE, '--methods', *CMP3, *TUNED, *NOCONT])
    for k, pu in enumerate(['15', '150', '250']):
        add(53 + k, f'platform_PU{pu}', 'A', 'sweep', f'Platform power P_U = {pu} W: weight of the controller (D-AO vs always-adjust vs static)',
            ['--P_U', pu, '--configs', SMALL[0], '--pmax', '30', '--methods', 'D-AO', 'AA-ARIS', 'Static-ARIS', '2S-SODPA*(EEpow)', *TUNED, *NOCONT])
    add(56, 'quant_study', 'B', 'study', 'Quantisation: signal gain, INR and SIR vs bits and N (R2#3, 2-bit plateau)',
        ['--study_config', STUDY, '--quant_study'], trials='study')
    add(57, 'ablation_qos_term', 'A', 'sweep', 'Ablation of the QoS-shortfall term (slope mu) in the phase objective, single P_max = 30 dBm',
        ['--configs', *MAIN, '--pmax', '30', '--methods', 'D-AO', 'D-AO(noQoSterm)', *TUNED, *SINGLE])
    add(59, 'ref_emin_sweep', 'A', 'sweep', 'Emin (minimum energy under QoS, the QoS-limited reference of [19]): P_max sweep, same protocol',
        ['--configs', *MAIN, '--pmax', *PM, '--methods', 'Emin', *NOCONT])
    add(60, 'refs_30dBm', 'A', 'sweep', 'Reference schemes at 30 dBm (Emin, random phases), paired with D-AO',
        ['--configs', *MAIN, '--pmax', '30', '--methods', 'D-AO', 'Emin', 'Random-phase', *TUNED, *SINGLE])
    # phase A5: robustness to the stopping rule, and the controller study with a non-binding budget
    TIGHT = ['--dao_max_ao', '40', '--dao_tol', '1e-6', '--sodpa_max_ao', '40', '--sodpa_tol', '1e-6', '--baseline_init', 'grad']
    add(61, 'stop_tight_tuned', 'A', 'sweep', 'Tighter stopping rule (40 iterations, tolerance 1e-6) for D-AO and the tuned baselines, 30 dBm',
        ['--configs', *MAIN, '--pmax', '30', '--methods', 'D-AO', '2S-SODPA*(EEpow)', '2S-SODPA*', *TUNED, *TIGHT])
    add(62, 'stop_tight_literal', 'A', 'sweep', 'Tighter stopping rule for D-AO and the literal baseline, 30 dBm',
        ['--configs', *MAIN, '--pmax', '30', '--methods', 'D-AO', '2S-SODPA*', *TIGHT])
    add(63, 'ctrl_study_free_budget', 'B', 'study', 'Controller-power multiplier study with a non-binding ARIS energy budget (E_max = 20000 J)',
        ['--study_config', STUDY, '--ctrl_study', '--E_max', '20000'], trials='study')
    return E


QUICK_SET = {'00', '03', '05', '12', '21', '22'}


# ----------------------------------------------------------------------------- helpers
def vals(args, flag):
    if flag not in args: return []
    i = args.index(flag) + 1; out = []
    while i < len(args) and not args[i].startswith('--') and not (args[i].startswith('-') and not args[i][1:].replace('.', '').isdigit()):
        out.append(args[i]); i += 1
    return out


def est_runs(e, trials):
    a = e['args']
    if e['kind'] != 'sweep': return None
    return len(vals(a, '--configs')) * len(vals(a, '--pmax')) * len(vals(a, '--methods')) * trials


def command(e, args, folder):
    cmd = [sys.executable, '-W', 'ignore', ARIS] + list(getattr(args, 'extra', None) or []) + e['args']   # entry flags come LAST and win over --extra
    tr = args.trials if e['trials'] == 'main' else args.trials_study
    if e['kind'] in ('sweep', 'sweepstudy'): cmd += ['--trials', str(tr), '--workers', str(args.workers)]
    elif e['kind'] == 'study': cmd += ['--trials', str(tr)]
    return cmd + ['--out', folder]


def check_version():
    """Refuse to start with an outdated aris_dao.py (an old copy lacks flags and fixes used by the plan)."""
    if not os.path.exists(ARIS):
        sys.exit(f"ERROR: {ARIS} not found. Put aris_dao.py in the same folder as run_all.py.")
    r = subprocess.run([sys.executable, '-W', 'ignore', ARIS, '--version'], capture_output=True, text=True)
    got = r.stdout.strip()
    if r.returncode != 0 or got != REQUIRED_VERSION:
        sys.exit(f"ERROR: aris_dao.py is outdated or wrong (found '{got or 'no --version flag'}', need '{REQUIRED_VERSION}').\n"
                 "Download the LATEST aris_dao.py and replace the old copy, then run again.")


def summarize_folder(folder, show=(-10, 10, 30, 50)):
    out = []
    for f in sorted(glob.glob(os.path.join(folder, 'results_*.csv'))):
        rows = list(csv.DictReader(open(f)))
        out.append(f"\n== {os.path.basename(f)}")
        out.append(f"{'method':<22}{'Pmax':>5}{'EE':>7}{'+-':>5}{'outage':>8}{'feas':>6}{'F_act':>6}{'INR':>6}")
        for x in rows:
            if int(float(x['pmax_dBm'])) in show:
                out.append(f"{x['method']:<22}{int(float(x['pmax_dBm'])):>5}{float(x['ee']):>7.0f}{float(x['ee_ci95']):>5.0f}"
                           f"{float(x['outage']):>8.3f}{float(x['feas_frac']):>6.2f}{float(x['F_active']):>6.1f}{float(x['inr_db']):>6.1f}")
    for f in sorted(glob.glob(os.path.join(folder, 'paired_*.csv'))):
        rows = list(csv.DictReader(open(f)))
        out.append(f"\n== {os.path.basename(f)}  (EE gain of D-AO over each method, paired over the same drops)")
        out.append(f"{'baseline':<22}{'Pmax':>5}{'gain %':>8}{'+-':>6}{'wins':>6}")
        for x in rows:
            if int(float(x['pmax_dBm'])) in show:
                out.append(f"{x['baseline']:<22}{int(float(x['pmax_dBm'])):>5}{float(x['rel_gain_pct']):>8.1f}{float(x['rel_ci95_pct']):>6.1f}{float(x['DAO_wins']):>6.1f}")
    return '\n'.join(out)


def sh(cmd):
    return shlex.join(cmd) if hasattr(shlex, 'join') else ' '.join(cmd)


def run_exp(e, args):
    folder = os.path.join(args.root, e['name']); os.makedirs(folder, exist_ok=True)
    done = os.path.join(folder, 'DONE.json')
    if os.path.exists(done) and not args.force:
        print(f"  [skip ] {e['name']} (already done)", flush=True); return
    for f in ('FAILED.txt',):
        if os.path.exists(os.path.join(folder, f)): os.remove(os.path.join(folder, f))
    cmd = command(e, args, folder)
    env = dict(os.environ, PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    print(f"  [start] {e['name']}", flush=True); t0 = time.time()
    with open(os.path.join(folder, 'console.txt'), 'w') as f:
        f.write('$ ' + sh(cmd) + '\n\n'); f.flush()
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=env).returncode
    dt = time.time() - t0
    if rc == 0:
        json.dump(dict(command=sh(cmd), seconds=round(dt, 1), finished=time.strftime('%Y-%m-%d %H:%M:%S')), open(done, 'w'), indent=1)
        print(f"  [done ] {e['name']}  ({dt/60:.1f} min)", flush=True)
    else:
        open(os.path.join(folder, 'FAILED.txt'), 'w').write(f'return code {rc}; see console.txt\n')
        print(f"  [FAIL ] {e['name']}  (return code {rc}; see {folder}/console.txt)", flush=True)


def status(e, args):
    d = os.path.join(args.root, e['name'])
    if os.path.exists(os.path.join(d, 'DONE.json')):
        j = json.load(open(os.path.join(d, 'DONE.json'))); return 'done', j['seconds'] / 60, j['command']
    if os.path.exists(os.path.join(d, 'FAILED.txt')): return 'FAILED', None, ''
    return 'not run', None, ''


def write_reports(plan, args):
    rows = ['| # | folder | purpose | status | min | command |', '|---|---|---|---|---|---|']
    for e in plan:
        st, mins, c = status(e, args)
        rows.append(f"| {e['name'][:2]} | `{e['name']}` | {e['purpose']} | {st} | {'' if mins is None else f'{mins:.1f}'} | `{c}` |")
    open(os.path.join(args.root, 'INDEX.md'), 'w').write('# Experiment index\n\n' + '\n'.join(rows) + '\n')
    open(os.path.join(args.root, 'README.md'), 'w').write(
        '# Results of the ARIS EE study\n\n'
        'Produced by `run_all.py` (code: `aris_dao.py`). Every folder is one experiment; `INDEX.md` lists purpose, status and the exact command; '
        '`SUMMARY.txt` holds the key numbers of all of them in one place.\n\n'
        'Inside a folder: `results_<config>.csv` (mean and 95% CI over Monte-Carlo drops), `paired_<config>.csv` (D-AO gain over each method on the SAME drops), '
        '`fig*.png`, `params_<config>.json` and `params_table_<config>.tex` (full setup, algorithm switches and command line), `console.txt` (everything the run printed).\n\n'
        'Notes: Emin is a QoS-limited operating point (minimum energy for the required rate), so its EE does not depend on P_max by construction. '
        'Timing columns of the sweeps are measured under parallel load and are indicative only; the isolated measurement is in `23_complexity`.\n')
    out = []
    for e in plan:
        d = os.path.join(args.root, e['name']); st, _, _ = status(e, args)
        out.append('=' * 100 + f"\n{e['name']}   [{st}]\n{e['purpose']}\n" + '=' * 100)
        if st != 'done': out.append('(not available)\n'); continue
        has = any(f.startswith('results_') and f.endswith('.csv') for f in os.listdir(d))
        if has:
            out.append(summarize_folder(d))
        else:
            lines = open(os.path.join(d, 'console.txt')).read().splitlines()
            out.append('\n'.join(lines[:220]) + ('\n... (truncated; see console.txt)' if len(lines) > 220 else '') + '\n')
    open(os.path.join(args.root, 'SUMMARY.txt'), 'w').write('\n'.join(out))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='results_final30')
    ap.add_argument('--workers', type=int, default=4, help='CPU cores to use (sweeps use all of them; serial studies run this many at a time)')
    ap.add_argument('--trials', type=int, default=30, help='Monte-Carlo drops for the comparison sweeps')
    ap.add_argument('--trials-study', dest='trials_study', type=int, default=30, help='drops for the studies (lower it, e.g. 10, to save hours)')
    ap.add_argument('--quick', action='store_true', help='tiny configurations, 2 drops, a subset of experiments: tests the pipeline in minutes')
    ap.add_argument('--only', default=None, help="comma list of experiment numbers or name parts, or 'all'")
    ap.add_argument('--skip', default=None, help='comma list of experiment numbers or name parts to skip')
    ap.add_argument('--force', action='store_true', help='redo experiments that are already done')
    ap.add_argument('--dry-run', dest='dry', action='store_true', help='print the plan and commands only')
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='extra aris_dao.py flags appended to every command (put LAST)')
    args = ap.parse_args()
    if args.quick:
        args.trials = min(args.trials, 2); args.trials_study = min(args.trials_study, 2)
    plan = make_plan(args.quick); full_plan = list(plan)      # reports always cover the FULL plan

    def match(e, spec):
        def one(t):
            t = t.strip()
            if not t: return False
            return e['name'].startswith(t.zfill(2) + '_') if t.isdigit() else t in e['name']   # numbers match the prefix only
        return any(one(t) for t in spec.split(','))
    if args.only and args.only != 'all': plan = [e for e in plan if match(e, args.only)]
    elif args.quick and not args.only: plan = [e for e in plan if e['name'][:2] in QUICK_SET]
    if args.skip: plan = [e for e in plan if not match(e, args.skip)]

    check_version()
    os.makedirs(args.root, exist_ok=True)
    print(f"run_all: {len(plan)} experiments -> {args.root}   (workers={args.workers}, trials={args.trials}/{args.trials_study}{', QUICK' if args.quick else ''})")
    tot = 0
    for e in plan:
        n = est_runs(e, args.trials); line = f"  {e['name']:<24}{e['phase']:>2}  {e['kind']:<10}"
        if n: tot += n; line += f" ~{n} algorithm runs"
        print(line)
    if tot: print(f"  sweeps: ~{tot} algorithm runs in total; at ~20 s per run that is ~{tot*20/3600/max(1,args.workers):.1f} h of wall-clock with {args.workers} workers "
                  "(the serial studies add more; they run concurrently, one core each)")
    if args.dry:
        for e in plan: print('\n$ ' + sh(command(e, args, os.path.join(args.root, e['name']))))
        return
    t0 = time.time()
    for e in [e for e in plan if e['phase'] == '0']: run_exp(e, args)
    for e in [e for e in plan if e['phase'] == 'A']: run_exp(e, args)
    b = [e for e in plan if e['phase'] == 'B']
    if b:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            list(ex.map(lambda x: run_exp(x, args), b))
    for e in [e for e in plan if e['phase'] == 'C']: run_exp(e, args)
    write_reports(full_plan, args)
    print(f"\nfinished in {(time.time()-t0)/3600:.2f} h.  Open {args.root}/SUMMARY.txt  (index: INDEX.md)")


if __name__ == '__main__':
    main()
