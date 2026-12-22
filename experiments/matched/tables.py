"""Generate compact paper and supplement table bodies from the checked JSON."""
from pathlib import Path
import argparse,json
NAMES=('Waterfront','Waterfront','Waterfront','Scan','Held out','Whole map')
SHORT=('Shore 1k','Shore 4k','Shore','Scan','Held out','Whole map')

def article(data):
    lines=[r'\begin{table}[t]',
    r'\caption{Wall time per recording in milliseconds. Each method includes planning, reset, rendering and synchronous readback after shared scene preparation. Schedules use full simulation (F), fixed debris selection (R), last-use debris (L), fixed reachable drivers with last-use debris (H) or driver deadlines (P). Times are medians. Ratios are medians of ten paired ratios. The first two paths run for 1,024 and 4,096 ticks. Others run for 10,240.}',
    r'\label{tab:matched}',r'\centering\small\setlength{\tabcolsep}{2.4pt}',
    r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}',
    r'\toprule',r'View & F & R & L & H & P & F/P & H/P \\',r'\midrule']
    for name,row in zip(SHORT,data):
        t=row['methods']
        entry=[name]+[f"{t[m]['total_ms']['median']:.0f}" for m in 'FRLHP']
        entry.extend([f"{row['ratios']['FP']['median']:.3f}",f"{row['ratios']['HP']['median']:.3f}"])
        lines.append(' & '.join(entry)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular*}',r'\end{table}'])
    return '\n'.join(lines)+'\n'

def supplement(data):
    lines=[r'\begin{table*}[t]',
    r'\caption{Does stopping the driver history help? Intervals are percentile bootstrap ranges (95\%, 20,000 draws) over ten paired recording ratios. Wins count P beating H. The final four columns are P frame latencies in milliseconds over all repetitions, including readback. A driver or debris tick advances one road for one step. Work counts are in millions of road ticks.}',
    r'\label{tab:paired}',r'\centering\small\setlength{\tabcolsep}{2.8pt}',
    r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrr@{}}',
    r'\toprule',r'View & Ticks & H driver & P driver & P debris & F/P interval & H/P interval & Wins & p50 & p95 & p99 & Max \\',r'\midrule']
    for name,row in zip(NAMES,data):
        t=row['methods'];r=row['ratios']
        entry=[name,f"{row['ticks']:,}",f"{t['H']['drivers']/1e6:.3f}",f"{t['P']['drivers']/1e6:.3f}",f"{t['P']['detail']/1e6:.3f}"]
        for k in ('FP','HP'):
            lo,hi=r[k]['ci95']
            entry.append(f"[{lo:.3f}, {hi:.3f}]")
        entry.append(str(r['HP']['wins']))
        entry.extend(f"{t['P']['latency_ms'][k]:.2f}" for k in ('p50','p95','p99','worst'))
        lines.append(' & '.join(entry)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular*}',r'\end{table*}'])
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',type=Path,default=Path('results'))
    folder=ap.parse_args().folder
    data=json.loads((folder/'summary.json').read_text())
    assert [r['path'] for r in data]==['shore1024','shore4096','shore','scan','heldout','map']
    (folder/'paper-table.tex').write_text(article(data))
    (folder/'supplement-table.tex').write_text(supplement(data))
