"""Intent: Mistral 5 Nano on Strata, plain against the sure stop client: times, speed with a paired bootstrap interval, accuracy. Usage: mistral_report.py <live_proxy output> (from lab/ or scripts/)
Constraints: read-only, fixed seed. Boundary conditions: problems without both modes are dropped."""
import statistics as st, sys
from live_report import load, interval
m, rows = load(sys.argv[1]); f = lambda s: sum(v['plain']['s'] for v in s) / sum(v['sure']['s'] for v in s); g = lambda s: 100 * st.mean(v['sure']['ok'] - v['plain']['ok'] for v in s)
print(len(rows), 'problems, speed %.2fx [%.2f, %.2f]' % (f(rows), *interval(rows, f)), 'accuracy %+.1f points [%+.1f, %+.1f]' % (g(rows), *interval(rows, g)))
for k in ('plain', 'sure'): print(k, 'mean %.1f s, median %.1f s, correct %d, at the limit %d, forced %d, errors %d, tokens %.0f' % (st.mean(v[k]['s'] for v in rows), st.median(v[k]['s'] for v in rows), sum(v[k]['ok'] for v in rows), sum(v[k]['reason'] == 'limit' for v in rows), sum(v[k]['how'] == 'forced' for v in rows), sum(v[k]['reason'] == 'error' for v in rows), st.mean(v[k]['tokens'] for v in rows)))
r = [v['plain']['s'] / v['sure']['s'] for v in rows]; print('slower %d, median problem %.2fx, largest %.1fx, probes %.1f%% of the time' % (sum(x < 1 for x in r), st.median(r), max(r), 100 * sum(v['sure']['probe_s'] for v in rows) / sum(v['sure']['s'] for v in rows)))
