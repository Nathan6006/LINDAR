"""run_part3.py -- ONE command that rebuilds the structure-activity results (paper section 2.6) from data/ and writes the live-number tables.

    python3 -I results/06_structure_activity/scripts/run_part3.py --jobs 6            # full chain (about 20-30 min wall at 6 jobs, ~2.9 h CPU)
    python3 -I results/06_structure_activity/scripts/run_part3.py --list              # headlines, steps, estimated seconds
    python3 -I results/06_structure_activity/scripts/run_part3.py --only B01,C01 --jobs 6   # the steps those headlines need (no tables beyond headlines)
    python3 -I results/06_structure_activity/scripts/run_part3.py --tables-only       # rebuild the tables from an existing outputs/cache/

What it does
  1. runs the step DAG of registry.py in dependency order, up to --jobs steps at a time (single-threaded BLAS and P3_NPROC=1 per step, so at most 6 busy processes in total);
     p3feat_v2.py builds the per-molecule feature table, whose compat copy becomes outputs/cache/mol_features.csv.gz;
  2. extracts the headline numbers (extract.py) and compares them with inputs/expected_headline_values.csv
     (status same | within_tolerance | differs | missing);
  3. runs the gap-fill scripts, then writes outputs/headlines.csv, outputs/headline_values.csv, outputs/part3_numbers.csv/.md and
     outputs/part3_matrix.csv.
A full run starts from an empty outputs/cache/ (every step recomputes); --resume keeps finished steps (marker files in
outputs/cache/.done/).  The corpus in data/ is only read; its md5 is checked before and after.
Exit codes: 0 all headlines same or within tolerance; 10 at least one headline differs; 11 a step failed; 3 data/ changed during the run.
"""
import os, sys, re, json, time, shutil, hashlib, argparse, subprocess, threading, datetime
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(FOLDER))
CACHE = os.path.join(FOLDER, "outputs", "cache")
OUTD = os.path.join(FOLDER, "outputs")
INP = os.path.join(FOLDER, "inputs")
sys.path.insert(0, HERE)
import registry as REG, extract as X   # noqa: E402

COUNT_RE = re.compile(r"^(n_|k_|labs|pubs|studies|pairs|publications|blocks|exps|pos$|neg$|k$|K$)")
REL = "results/06_structure_activity/scripts/"


def is_count(label):
    return bool(COUNT_RE.match(label))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def data_md5():
    return {a: md5(os.path.join(ROOT, "data", f"data_{a}.csv")) for a in ("vitro", "vivo")}


# ------------------------------------------------------------------------------------------------ plan
def all_needs(sid):
    n = list(REG.STEPS[sid]["needs"])
    if sid not in ("p3feat", "v4_h3", "v4_h4") and "p3feat" not in n:
        n.append("p3feat")
    return n


def closure(sids):
    seen, order = set(), []

    def visit(s):
        if s in seen:
            return
        seen.add(s)
        for d in all_needs(s):
            visit(d)
        order.append(s)
    for s in sids:
        visit(s)
    return order


def command_text(sid):
    st = REG.STEPS[sid]
    return "python3 -I " + REL + " ".join([st["script"]] + list(st["args"]))


def est(sids):
    return sum(REG.EST_SECONDS.get(s, 60) for s in sids)


# ------------------------------------------------------------------------------------------------ execution
def run_step(sid, jobs_env, timeout):
    st = REG.STEPS[sid]
    logp = os.path.join(CACHE, "logs", sid + ".log")
    env = dict(os.environ); env.update(jobs_env); env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-I", os.path.join(HERE, st["script"])] + list(st["args"])
    if sid == "p3feat":
        cmd += ["--jobs", "5"]
    t0 = time.time()
    with open(logp, "w") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n"); lf.flush()
        try:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = -9; lf.write(f"\nTIMEOUT after {timeout}s\n")
    if rc == 0 and sid == "p3feat":
        shutil.copy2(os.path.join(CACHE, "mol_features_v2_compat.csv.gz"), os.path.join(CACHE, "mol_features.csv.gz"))
    if rc == 0:
        open(os.path.join(CACHE, ".done", sid), "w").write(f"{time.time() - t0:.1f}\n")
    return sid, rc, time.time() - t0


def execute(order, jobs, timeout, resume, log):
    status = {}
    if resume:
        for s in order:
            if os.path.exists(os.path.join(CACHE, ".done", s)):
                status[s] = "ok"; log(f"RESUME {s} (marker present)")
    else:
        for s in order:
            p = os.path.join(CACHE, ".done", s)
            if os.path.exists(p):
                os.remove(p)
    jobs_env = {"OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "P3_NPROC": "1"}
    pending = [s for s in order if s not in status]
    pending.sort(key=lambda s: -REG.EST_SECONDS.get(s, 60))           # long steps first among the ready ones
    running = {}
    times = {}
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        while pending or running:
            dead = [s for s in pending if any(status.get(d) in ("failed", "skipped") for d in all_needs(s))]
            for s in dead:
                status[s] = "skipped"; pending.remove(s); log(f"SKIP   {s} (upstream failed)")
            for s in [s for s in pending if all(status.get(d) == "ok" for d in all_needs(s))]:
                if len(running) >= jobs:
                    break
                pending.remove(s)
                log(f"START  {s}: {command_text(s)}")
                running[ex.submit(run_step, s, jobs_env, timeout)] = s
            if not running:
                for s in list(pending):
                    status[s] = "skipped"; pending.remove(s)
                break
            done = [f for f in list(running) if f.done()]
            if not done:
                time.sleep(0.5); continue
            for f in done:
                s = running.pop(f); sid, rc, dt = f.result()
                status[sid] = "ok" if rc == 0 else "failed"; times[sid] = dt
                log(f"{'DONE  ' if rc == 0 else 'FAILED'} {sid} rc={rc} {dt:.0f}s")
    return status, times


# ------------------------------------------------------------------------------------------------ headline table
def classify(label, exp, new, tol):
    if exp is None and new is None:
        return "same", None
    if new is None:
        return "missing", None
    if exp is None:
        return "no_expected", None
    if isinstance(exp, str) or isinstance(new, str):
        return ("same" if str(exp) == str(new) else "differs"), None
    d = float(new) - float(exp)
    if exp != exp and new != new:
        return "same", 0.0
    if is_count(label):
        return ("same" if d == 0 else "differs"), d
    if abs(d) <= 1e-9:
        return "same", d
    return ("within_tolerance" if abs(d) <= tol else "differs"), d


def tables(sel, step_status, hl_steps, log):
    import pandas as pd
    X.clear_cache()
    ex = pd.read_csv(os.path.join(INP, "expected_headline_values.csv"), dtype=str, keep_default_na=False)
    exp = {(r.id, r.key): float(r.expected) for r in ex.itertuples()}
    long, wide = [], []
    for h in sel:
        vals, errs = X.extract_all(h["keys"], CACHE)
        failed = [s for s in hl_steps[h["id"]] if step_status.get(s) != "ok"]
        st = "same"; parts = []
        for k, spec in h["keys"].items():
            e = exp.get((h["id"], k)); v = vals.get(k)
            s, d = classify(k, e, v, 0.0 if is_count(k) else h["tol"])
            long.append(dict(id=h["id"], key=k, spec=spec, value=v, expected=e, difference=d, tolerance=(0 if is_count(k) else h["tol"]), status=s, error=errs.get(k, "")))
            parts.append(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}")
            if s in ("differs", "missing"):
                st = "differs"
            elif s == "within_tolerance" and st == "same":
                st = "within_tolerance"
        if failed:
            st = "step_failed"
        outs = sorted({spec.split(":", 1)[1].split("|", 1)[0] for spec in h["keys"].values()})
        cmds = " ; ".join(command_text(s) for s in hl_steps[h["id"]])
        wide.append(dict(id=h["id"], stream=h["stream"], description=h["description"], status=st, values="; ".join(parts), output_file=";".join(outs),
                         depends_on_data=h["data"], n_steps=len(hl_steps[h["id"]]), producing_commands=cmds))
    pd.DataFrame(long).to_csv(os.path.join(OUTD, "headline_values.csv"), index=False)
    pd.DataFrame(wide).to_csv(os.path.join(OUTD, "headlines.csv"), index=False)
    cnt = {}
    for w in wide:
        cnt[w["status"]] = cnt.get(w["status"], 0) + 1
    log(f"headlines vs expected values: {cnt}")
    return wide, cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="", help="comma list of headline ids or streams (a letter); default all")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--resume", action="store_true", help="keep finished steps (marker files in outputs/cache/.done/)")
    ap.add_argument("--tables-only", action="store_true", help="skip the steps; rebuild the tables from outputs/cache/")
    ap.add_argument("--timeout", type=int, default=3 * 3600, help="per-step timeout seconds")
    a = ap.parse_args()
    a.jobs = max(1, min(6, a.jobs))     # at most 6 concurrent step processes; steps with internal pools are forced to one worker (P3_NPROC=1)

    hs = REG.HEADLINES
    full = not a.only
    if a.only:
        ids = []
        for tok in a.only.split(","):
            tok = tok.strip()
            ids += [h["id"] for h in hs if h["stream"] == tok] if re.fullmatch(r"[A-Z]", tok) else [tok]
        bad = [i for i in ids if i not in {h["id"] for h in hs}]
        if bad:
            sys.exit(f"unknown headline id(s): {bad}")
        sel = [h for h in hs if h["id"] in set(ids)]
    else:
        sel = list(hs)
    hl_steps = {h["id"]: closure(h["steps"]) for h in sel}
    if a.list:
        print(f"{'id':5} {'str':3} {'steps':>5} {'est_s':>6}  description")
        for h in sel:
            print(f"{h['id']:5} {h['stream']:3} {len(hl_steps[h['id']]):5d} {est(hl_steps[h['id']]):6.0f}  {h['description'][:100]}")
        allsteps = closure(list(REG.STEPS) if full else [s for h in sel for s in h["steps"]])
        print(f"{len(sel)} headlines; {len(allsteps)} steps; estimated serial {est(allsteps):.0f} s")
        return
    order = closure(list(REG.STEPS) if full else [s for h in sel for s in h["steps"]])
    os.makedirs(os.path.join(CACHE, "logs"), exist_ok=True)
    if full and not a.resume and not a.tables_only:
        shutil.rmtree(CACHE); os.makedirs(os.path.join(CACHE, "logs"), exist_ok=True)
    os.makedirs(os.path.join(CACHE, ".done"), exist_ok=True)
    logf = open(os.path.join(CACHE, "driver.log"), "a")

    def log(m):
        s = f"{datetime.datetime.now().strftime('%H:%M:%S')} {m}"
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    before = data_md5(); t0 = time.time()
    if a.tables_only:
        status = {s: ("ok" if os.path.exists(os.path.join(CACHE, ".done", s)) else "missing") for s in order}
    else:
        log(f"{len(order)} steps, estimated serial {est(order):.0f} s, jobs {a.jobs}")
        status, times = execute(order, a.jobs, a.timeout, a.resume, log)
        json.dump(dict(status=status, seconds={k: round(v, 1) for k, v in times.items()}), open(os.path.join(CACHE, "step_status.json"), "w"), indent=1)
    after = data_md5()
    if before != after:
        log("data/ CHANGED during the run: INVALID"); sys.exit(3)
    wide, cnt = tables(sel, status, hl_steps, log)
    if any(v != "ok" for s, v in status.items() if s in order):
        log("steps not ok: " + ", ".join(f"{s}={v}" for s, v in status.items() if v != "ok"))
    if full or not a.only:
        for script in ("part3_numbers.py", "part3_matrix.py"):
            rc = subprocess.run([sys.executable, "-I", os.path.join(HERE, script)], cwd=ROOT).returncode
            log(f"{script} rc={rc}")
    log(f"wall {time.time() - t0:.0f} s; data md5 {before}")
    if any(v == "failed" for v in status.values()) or cnt.get("step_failed"):
        sys.exit(11)
    if cnt.get("differs"):
        sys.exit(10)


if __name__ == "__main__":
    main()
