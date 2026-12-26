"""Unattended driver for FLIP_AGENT_PC.md: train, validate, gate, report. Rerun to resume.

python -m training.flip_chain [--accept A,B]   # --accept: continue past a reviewed regression
"""
import argparse, csv, fcntl, json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path

import yaml
from scipy.stats import binomtest

from training.flip_train import steps

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO/'logs/flip_abcd'
REPORT, STATUS = ROOT/'REPORT.md', ROOT/'STATUS.txt'
STALL_S, ATTEMPTS = 3600, 3
child = None


def stamp():
    return time.strftime('%Y-%m-%d %H:%M')


def status(text):
    STATUS.write_text(f'{stamp()}  {text}\n')
    print(stamp(), text, flush=True)


def report(text):
    with REPORT.open('a') as f:
        f.write(text.rstrip()+'\n\n')


def kill_child(*_):
    if child and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def on_term(*_):
    kill_child()
    status('STOPPED by signal')
    sys.exit(143)


def last_activity(job, since):
    files = [job/'output.log', *ROOT.glob('train/*/episodes_*.jsonl'), *ROOT.glob('results/*')]
    return max([since]+[p.stat().st_mtime for p in files if p.exists()])


def run(label, cmd, env):
    """One job, in the directory layout of flip_pc_job. Retries crashes and stalls."""
    global child
    for attempt in range(1, ATTEMPTS+1):
        (ROOT/'jobs').mkdir(exist_ok=True)
        job = Path(tempfile.mkdtemp(prefix=label+'.', dir=ROOT/'jobs'))
        status(f'RUNNING {label} (attempt {attempt}) {job.relative_to(REPO)}')
        start = time.time()
        with (job/'output.log').open('w') as log:
            child = subprocess.Popen(cmd, cwd=REPO, env={**os.environ, **env}, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        (job/'pid').write_text(f'{child.pid}\n')
        stalled = False
        while child.poll() is None:
            time.sleep(15)
            if time.time()-last_activity(job, start) > STALL_S:
                stalled = True
                kill_child()
        rc = child.returncode
        (job/'.exit').write_text(f'{rc}\n')
        if rc == 0:
            return round((time.time()-start)/3600, 2)
        report(f'- {stamp()} **ANOMALIA** `{label}` próba {attempt}: rc={rc}'
               f'{", brak postępu 60 min" if stalled else ""}, log `{job.relative_to(REPO)}/output.log`')
        time.sleep(60)
    halt(f'{label}: {ATTEMPTS} nieudane próby')


def halt(reason):
    status('HALTED: '+reason)
    report(f'## {stamp()} ZATRZYMANO\n\n{reason}')
    sys.exit(3)


def result(model, mode, first=13000):
    return ROOT/'results'/f'{model}_{mode}_{first}_100_d{int(mode == "stress")}'


def validate(model, mode, first=13000, label=None):
    out = result(model, mode, first)
    label = label or f'{model}-{mode}'
    if not Path(f'{out}.csv').exists():
        run(label, ['bash', 'training/validate_flip.sh', model, mode],
            dict(N='100', FIRST=str(first), DELAY=str(int(mode == 'stress'))))
    rows = [json.loads(s) for s in Path(f'{out}.jsonl').read_text().splitlines() if s.startswith('{')]
    table = list(csv.DictReader(Path(f'{out}.csv').open()))
    if len(rows) != 600 or len(table) != 36:
        halt(f'{label}: {len(rows)} epizodów, {len(table)} wierszy (oczekiwane 600 i 36)')
    return {(r['height'], r['name'], r['seed']): r for r in rows}, table


def train(stage):
    out = ROOT/'train'/stage
    final = out/'ppo_board_final.zip'
    hours = None
    if not final.exists():
        hours = run(f'{stage}-train', ['bash', 'training/run_flip.sh', stage], {})
    cfg = yaml.safe_load((out/f'flip_{stage}.yaml').read_text())
    actual = steps(final)
    if actual < cfg['target_step']:
        halt(f'{stage}: {actual} < {cfg["target_step"]}')
    report(f'## {stamp()} Trening {stage} zakończony\n\n- Rodzic: `{cfg["parent"]}`\n'
           f'- Kroki: {actual} (cel {cfg["target_step"]}), czas {hours} h\n- Model: `{final.relative_to(REPO)}`')


def worse(new, old, keys, metric, bad):
    """One-sided exact McNemar p-value that `new` is worse, plus both counts."""
    lost = sum(bool(new[k][metric]) == bad and bool(old[k][metric]) != bad for k in keys)
    won = sum(bool(new[k][metric]) != bad and bool(old[k][metric]) == bad for k in keys)
    p = binomtest(lost, lost+won, .5, alternative='greater').pvalue if lost+won else 1.
    return p, sum(bool(old[k][metric]) for k in keys), sum(bool(new[k][metric]) for k in keys)


def regressions(new, old):
    found = []
    groups = [('razem', list(new), .05)]
    for h in sorted({k[0] for k in new}):
        groups.append((f'{h} m', [k for k in new if k[0] == h], .02))
        for name in sorted({k[1] for k in new if k[0] == h}):
            groups.append((f'{h} m {name}', [k for k in new if k[:2] == (h, name)], .01))
    for title, keys, limit in groups:
        for metric, bad in (('success', False), ('trip', True)):
            p, a, b = worse(new, old, keys, metric, bad)
            if p < limit:
                found.append(f'{title}: {metric} {a} → {b} na {len(keys)} (p={p:.4f})')
    a, b = (sum(r['spot'] for r in x.values()) for x in (old, new))
    if b-a >= 3:
        found.append(f'razem: kontakty ze Spotem {a} → {b} na 600')
    return found


def compare(title, new, old, names):
    (nr, nt), (orows, ot) = new, old
    lines = [f'## {stamp()} {title}', '', f'Wartości: {names[0]} → {names[1]}.', '',
             '| Baza | Start | 5/5 | force_trip | Spot | Powroty z naruszeniem | Retry | Mediana kroków |',
             '|---|---|---|---|---|---|---|---|']
    cols = ['success_5', 'trips', 'spot', 'flagged_returns', 'retries', 'median_success_steps']
    for o, n in zip(ot, nt):
        assert [o[k] for k in ('height', 'profile', 'button')] == [n[k] for k in ('height', 'profile', 'button')]
        if n['button'] == 'all':
            lines.append(f"| {n['height']} | {n['profile']} | "+' | '.join(f'{o[c]} → {n[c]}' for c in cols)+' |')
    lines += ['', '| Baza | Start | Przycisk | Wciśnięte/próby | Próby z podparciem | Odejścia/próbę | Udział palców | Promień mm | Kąt ° | Bok mm |',
              '|---|---|---|---|---|---|---|---|---|---|']
    qual = ['finger_share', 'radial_mm', 'axis_deg', 'lateral_mm']
    ratio = lambda r, k: f"{int(r[k])/max(1, int(r['attempts'])):.2f}"
    for o, n in zip(ot, nt):
        if n['button'] != 'all':
            lines.append(f"| {n['height']} | {n['profile']} | B{n['button']} | {o['pressed']}/{o['attempts']} → {n['pressed']}/{n['attempts']} | "
                         f"{ratio(o,'support_attempts')} → {ratio(n,'support_attempts')} | {ratio(o,'excursions')} → {ratio(n,'excursions')} | "
                         +' | '.join(f"{o['pressed_median_'+q]} → {n['pressed_median_'+q]}" for q in qual)+' |')
    mismatched = sum(nr[k]['layout'] != orows[k]['layout'] for k in nr)
    if mismatched:
        lines += ['', f'**Anomalia:** {mismatched}/600 par ma różną geometrię początkową.']
    found = regressions(nr, orows)
    lines += ['', '**Regresja:**' if found else '**Regresja:** brak według progów.', *('- '+x for x in found)]
    report('\n'.join(lines))
    return found


def main():
    global_lock = (ROOT/'chain.lock').open('a')
    fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parser = argparse.ArgumentParser()
    parser.add_argument('--accept', default='')
    accept = set(filter(None, parser.parse_args().accept.split(',')))
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # Ctrl-C and tmux kill-session
        signal.signal(sig, on_term)
    normal = {'base': validate('base', 'normal')}
    stress = {}
    against_base = {}
    parent = 'base'
    for stage in 'ABCD':
        train(stage)
        normal[stage] = validate(stage, 'normal')
        found = compare(f'{stage} względem {parent}, normal', normal[stage], normal[parent], (parent, stage))
        against_base[stage] = found if parent == 'base' else compare(
            f'{stage} względem base, normal', normal[stage], normal['base'], ('base', stage))
        if found and stage != 'D' and stage not in accept:
            validate('base', 'stress')
            halt(f'Regresja {stage} względem {parent}: '+'; '.join(found) +
                 f'. Następny etap nie został uruchomiony. Po decyzji: python -m training.flip_chain --accept {stage}')
        report(f'Decyzja: po {stage} '+('koniec treningów.' if stage == 'D' else 'kontynuacja.'))
        if stage in 'CD':
            stress[stage] = validate(stage, 'stress')
        parent = stage
    compare('D względem C, stress', stress['D'], stress['C'], ('C', 'D'))
    stress['base'] = validate('base', 'stress')
    compare('D względem base, stress', stress['D'], stress['base'], ('base', 'D'))
    total = lambda s, k: sum(r[k] for r in normal[s][0].values())
    pool = [s for s in 'ABCD' if not against_base[s]] or list('ABCD')
    best = max(pool, key=lambda s: (total(s, 'success'), -total(s, 'trip'), -ord(s)))
    report(f'## {stamp()} Kandydat końcowy: {best}\n\nBez regresji względem base: '
           f'{[s for s in "ABCD" if not against_base[s]] or "żaden"}. Sukcesy/600: '
           +', '.join(f'{s} {total(s, "success")}' for s in normal))
    for mode in ('normal', 'stress'):
        tag = '-stress' if mode == 'stress' else ''
        b = validate('base', mode, 14000, 'final-base'+tag)
        c = validate(best, mode, 14000, 'final-best'+tag)
        compare(f'OCENA KOŃCOWA {best} względem base, {mode}, ziarna 14000–14099', c, b, ('base', best))
    status(f'DONE, candidate {best}, see REPORT.md')


if __name__ == '__main__':
    (REPO/'logs/flip_abcd').mkdir(parents=True, exist_ok=True)
    main()
