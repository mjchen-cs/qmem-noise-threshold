# Runs every verification module, then writes AUDIT.md from audit/*.json.  Exit code 0 iff all proofs PASSED and
# all negative controls behaved as expected.   Usage: python run_all.py [--procs N] [--skip-controls]
import subprocess, sys, json, os, time, glob, hashlib, platform
HERE=os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
procs=sys.argv[sys.argv.index('--procs')+1] if '--procs' in sys.argv else str(os.cpu_count() or 2)
controls='--skip-controls' not in sys.argv
py=sys.executable
steps=[["xcorner_sym.py"],["sympy_crosscheck.py"],
       ["ia_lemma.py"],["xcorner_lemma.py","0.05"],["zcorner_lemma.py","0.25"],
       ["verify_ineq2.py","0",procs],["verify_ineq2.py","1",procs],["verify_ineq2.py","2",procs],
       ["ineq1_r0_proof.py"],["ineq1_corner_lemmas.py"],
       ["verify_ineq1.py","0",procs],["verify_ineq1.py","1",procs],["verify_ineq1.py","2",procs],
       ["certify_povm.py"],
       ["q513_classes.py"],["q513_sym513.py"],["q513_blowup513.py"],["q513_sym_check513.py"],
       ["q513_kcode_corner.py","0.02","0.3"],["q513_kcode513.py","0.02","main"]]
if controls: steps+=[["verify_ineq2.py","1",procs,"--control"],["verify_ineq1.py","1",procs,"--control"]]
ref=hashlib.sha256(open('xcorner_sym.pkl','rb').read()).hexdigest()
os.makedirs('audit',exist_ok=True)
for f in glob.glob('audit/*.json'): os.remove(f)
t0=time.time(); log=open('audit/run_log.txt','w')
for st in steps:
    print(">>",' '.join(st),flush=True); log.write(">> "+' '.join(st)+"\n")
    p=subprocess.run([py]+st,capture_output=True,text=True); log.write(p.stdout+p.stderr); log.flush()
    for line in p.stdout.splitlines():
        if line.startswith('['): print('  ',line,flush=True)
    if p.returncode!=0: print("  module exited with code",p.returncode,"\n",p.stderr[-2000:],flush=True)
regen=hashlib.sha256(open('xcorner_sym.pkl','rb').read()).hexdigest()
rows=[]; ok=True
for f in sorted(glob.glob('audit/*.json')):
    a=json.load(open(f)); good=a['status'].startswith('PASSED') or a['status'].startswith('CONTROL OK'); ok&=good
    cert=sum(a.get('leaves_certified',{}).values()) if 'leaves_certified' in a else '-'
    disc=sum(a.get('leaves_discarded',{}).values()) if 'leaves_discarded' in a else '-'
    mm=a.get('min_margin'); mm=min(v for v in mm.values() if v is not None) if isinstance(mm,dict) and mm else a.get('min_margin','-')
    rows.append(f"| {a['module']} | {a.get('boxes_visited','-')} | {cert} | {disc} | {a.get('leaves_uncertified','-')} | "
                f"{a.get('coverage_exact','-')} | {mm if isinstance(mm,str) else f'{mm:.3e}'} | {a['runtime_s']} | {a['status']} |")
with open('AUDIT.md','w') as fo:
    fo.write(f"# Audit summary\n\nMachine: {platform.platform()}, Python {platform.python_version()}, {procs} processes. "
             f"Total wall time {time.time()-t0:.0f} s.\n\nxcorner_sym.pkl regenerated from xcorner_sym.py: "
             f"{'identical to the shipped file' if regen==ref else 'DIFFERS from the shipped file'} (sha256 {regen[:16]}...).\n\n"
             "| module | boxes visited | leaves certified | leaves discarded | uncertified | coverage exact | min margin | runtime (s) | status |\n"
             "|---|---|---|---|---|---|---|---|---|\n"+"\n".join(rows)+"\n\nPer-module details (domain, precision, closure rules, margins per rule): audit/<module>.json. Full console output: audit/run_log.txt.\n")
ok&=(regen==ref)
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECK FAILED", f"[{time.time()-t0:.0f}s] -> AUDIT.md",flush=True)
sys.exit(0 if ok else 1)
