"""Recompute test MAE, validation MAE, evaluations and time per strategy from results/runs/results_all.jsonl."""
import json, os, statistics as st, collections
here = os.path.dirname(os.path.abspath(__file__))
g = collections.defaultdict(list)
for line in open(os.path.join(here, "..", "results", "runs", "results_all.jsonl")):
    r = json.loads(line)
    g[(r["network"], r["method"])].append(r)
print("network  method      n  test_MAE     SD  val_MAE  evals  opt_min")
for (net, m), v in sorted(g.items(), key=lambda kv: st.mean(x["test"]["MAE"] for x in kv[1])):
    t = [x["test"]["MAE"] for x in v]
    print(f"{net:7s}  {m:10s} {len(v):2d}  {st.mean(t):8.1f}  {st.stdev(t):5.1f}  "
          f"{st.mean(x['best_fitness_MW'] for x in v):7.1f}  {st.mean(x['n_evals'] for x in v):5.0f}  "
          f"{st.mean(x['opt_time_s'] for x in v) / 60:7.1f}")
