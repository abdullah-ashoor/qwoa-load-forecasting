#!/usr/bin/env python3
"""
Year-ahead probabilistic load forecasting: QWOA, WOA, GA, PSO, random search and default settings
tuning LSTM / BiLSTM sequence models, with split-conformal prediction intervals.
Runs unchanged on Kaggle (notebook) and in Spyder / a terminal.

PREREQUISITE: prepare_year_ahead_load.py has created <prep>/stage_tune.npz and stage_final.npz.

Design
  * Block-sequence networks: a block of S hours of ex-ante covariates -> load of every hour of the block.
  * Tuning stage : train on year 1; fitness = MAE on the validation blocks of year 2 (scaled units).
  * Final stage  : retrain on years 1-2 for the epoch count found in tuning; forecast year 3 once.
  * Intervals    : split-conformal, scores from the calibration blocks of year 2 (model trained on year 1).
  * Fitness is deterministic for a given hyperparameter vector (fixed seed), so evaluations are cached on disk.
    "Evaluations used" and "optimization time" count the unique configurations an optimizer run trained,
    whether they were trained now or served from the cache (the stored training time is added).
  * Everything is saved after each (run, network, method): the script resumes where it stopped.

Examples
  python qwoa_load_experiment.py --preset smoke --networks LSTM --methods QWOA,WOA --runs 1
  python qwoa_load_experiment.py --preset pilot --networks LSTM --gpu 0
  python qwoa_load_experiment.py --preset full  --networks BiLSTM --gpu 1 --runs 5
Notebook:  %run qwoa_load_experiment.py --preset pilot --networks LSTM
"""
import argparse
import json
import math
import os
import time

import numpy as np

# =========================================================================== SETTINGS
PRESETS = {
    "smoke": dict(N=4, TMAX=2, MAX_EPOCHS=3, NN_PATIENCE=2),      # code test only
    "pilot": dict(N=8, TMAX=10, MAX_EPOCHS=100, NN_PATIENCE=8),   # first look, reduced budget
    "full": dict(N=10, TMAX=50, MAX_EPOCHS=100, NN_PATIENCE=8),   # N and Tmax as in the wind paper
    "final": dict(N=10, TMAX=30, MAX_EPOCHS=100, NN_PATIENCE=8),  # v4: enough iterations for the Q-table to learn
}
COMMON = dict(EARLY_TOL=1e-4,      # optimizer early stop: improvement of best scaled MAE over EARLY_PATIENCE iters
              EARLY_PATIENCE=10,   # (the 1e-4 tolerance is applied to scaled MAE)
              K_ALIGN=4,           # random block alignments per training epoch
              FIT_SEED=0,
              FIT_SEEDS=1,         # tuning stage: fitness = mean validation MAE over this many seeds (1 = single fit, as in the pilot)
              FIT_LAMBDA=0.0,      # fitness = mean + FIT_LAMBDA * SD over the seeds (penalizes unstable configurations)
              FINAL_SEEDS=1,       # final stage: forecast = mean of this many independently trained models (1 = single model)
              ALPHAS=(0.10, 0.05))

# Search space (all optimizers work in the unit hypercube [0,1]^7 and share this decoder)
LR_LOG = (-4.0, -2.0)              # log10 learning rate, quantized to 0.05   
BATCH = [8, 16, 32, 64]            # blocks per batch                          
LAYERS = [1, 2]
U1 = [32, 64, 128, 256]
U2 = [32, 64, 128]                 # used if layers == 2, constrained U2 <= U1
DROP_MAX = 0.5                     # dropout in [0, 0.5], quantized to 0.05
SOPT = [24, 72, 168, 336]          # block length S (replaces the look-back window)
DIM = 7
DEFAULT_HP = dict(lr_log=-3.0, batch=32, layers=1, u1=64, u2=0, dropout=0.2, S=72)   # untuned baseline configuration

# ---- Q-WOA settings (fixed for all runs)
QW = dict(gamma=0.8, alpha_max=0.5, alpha_min=0.05, alpha_lambda=0.06,
          eps_max=1.0, eps_min=0.05, eps_lambda=0.06,
          w1=1.0, w2=0.1, sigma_thr=0.15, b=1.0)
# State bins. "paper": 3 x 3 x 3 x 4 x 5 = 540 states (not used in the reported experiment).
# "coarse" (v4 default): 2 x 2 x 2 x 2 x 3 = 48 states, so each state is visited several times within 30 iterations.
Q_BINS = {"paper": (dict(f_norm=[-0.20, -0.05], df=[-1e-3, -1e-4], sigma=[0.15, 0.30], d_avg=[0.3, 0.6, 0.9]), 5),
          "coarse": (dict(f_norm=[-0.05], df=[-1e-4], sigma=[0.20], d_avg=[0.5]), 3)}
Q_MODE = "coarse"
Q_EDGES, T_BINS = Q_BINS[Q_MODE]


def n_states():
    n = T_BINS
    for k in ("f_norm", "df", "sigma", "d_avg"):
        n *= len(Q_EDGES[k]) + 1
    return n
# ---- GA and PSO settings (typical textbook values)
GA = dict(pc=0.8, sigma=0.1, tour_k=3, blx=0.5)
PSO = dict(w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vmax=0.2)

NETS = ["LSTM", "BiLSTM"]
METHODS = ["QWOA", "WOA", "GA", "PSO", "RS", "DEFAULT", "QWOA_eps1", "QWOA_eps0", "TPE"]   # eps1/eps0: ablation V2, V3
_TF = None


def _tf():
    global _TF
    if _TF is None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        _TF = tf
    return _TF


# =========================================================================== SEARCH SPACE
def _pick(x, opts):
    return opts[min(int(x * len(opts)), len(opts) - 1)]


def decode(x):
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    lr_log = round(round((LR_LOG[0] + (LR_LOG[1] - LR_LOG[0]) * x[0]) / 0.05) * 0.05, 2)
    layers = _pick(x[2], LAYERS)
    u1 = _pick(x[3], U1)
    u2 = min(_pick(x[4], U2), u1) if layers == 2 else 0
    return dict(lr_log=lr_log, batch=_pick(x[1], BATCH), layers=layers, u1=u1, u2=u2,
                dropout=round(round(x[5] * DROP_MAX / 0.05) * 0.05, 2), S=_pick(x[6], SOPT))


# =========================================================================== NETWORK
def make_model(kind, F, hp):
    tf = _tf()
    L = tf.keras.layers
    S = hp["S"]
    rec = (lambda u: L.Bidirectional(L.LSTM(u, return_sequences=True))) if kind == "BiLSTM" \
        else (lambda u: L.LSTM(u, return_sequences=True))
    m = tf.keras.Sequential()
    m.add(L.Input(shape=(S, F)))
    m.add(rec(hp["u1"]))
    m.add(L.Dropout(hp["dropout"]))
    if hp["layers"] == 2:
        m.add(rec(hp["u2"]))
        m.add(L.Dropout(hp["dropout"]))
    m.add(L.Dense(1))
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=10 ** hp["lr_log"]), loss="mse")
    return m


def predict_range(model, Z, a, b, S):
    """Prediction of every row in [a, b) from overlapping blocks (stride S/2), edge-weighted average."""
    stride = max(S // 2, 1)
    starts = list(range(a, b - S + 1, stride))
    if starts[-1] + S < b:
        starts.append(b - S)
    sw = np.lib.stride_tricks.sliding_window_view(Z, (S, Z.shape[1]))[:, 0]
    P = model.predict(np.ascontiguousarray(sw[np.array(starts)]), batch_size=256, verbose=0)[..., 0]
    pos = (np.arange(S) + 0.5) / S
    w = np.maximum(1.0 - np.abs(2 * pos - 1.0), 0.05)
    num, den = np.zeros(b - a), np.zeros(b - a)
    for s, p in zip(starts, P):
        num[s - a:s - a + S] += w * p
        den[s - a:s - a + S] += w
    return num / den


def fit_model(kind, hp, Z, y, a, b, seed, cfg, val=None, fixed_epochs=None):
    """Train on rows [a, b). With val=(ea, eb, idx_val): early stopping on validation MAE (scaled).
    With fixed_epochs: train exactly that many epochs."""
    tf = _tf()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    S = hp["S"]
    Z = Z.astype(np.float32)
    y = y.astype(np.float32)
    swZ = np.lib.stride_tricks.sliding_window_view(Z, (S, Z.shape[1]))[:, 0]
    swy = np.lib.stride_tricks.sliding_window_view(y, S)
    m = make_model(kind, Z.shape[1], hp)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    def one_epoch():
        starts = np.concatenate([np.arange(a + int(rng.integers(0, S)), b - S + 1, S)
                                 for _ in range(cfg["K_ALIGN"])])
        h = m.fit(swZ[starts], swy[starts][..., None], batch_size=hp["batch"], epochs=1, shuffle=True, verbose=0)
        return float(h.history["loss"][0])

    if fixed_epochs is not None:
        tl = [one_epoch() for _ in range(fixed_epochs)]
        return m, dict(time=time.perf_counter() - t0, epochs=fixed_epochs, train_loss=tl)
    ea, eb, ival = val
    best, best_w, best_ep, bad, ep = np.inf, None, 0, 0, 0
    tl, vm, vs = [], [], []                      # per-epoch curves: train MSE, validation MAE, validation MSE (scaled units)
    for ep in range(1, cfg["MAX_EPOCHS"] + 1):
        tl.append(one_epoch())
        pred = predict_range(m, Z, ea, eb, S)
        v = float(np.mean(np.abs(pred[ival - ea] - y[ival])))
        vm.append(v)
        vs.append(float(np.mean((pred[ival - ea] - y[ival]) ** 2)))
        if v < best - 1e-6:
            best, best_w, best_ep, bad = v, m.get_weights(), ep, 0
        else:
            bad += 1
            if bad >= cfg["NN_PATIENCE"]:
                break
    m.set_weights(best_w)
    return m, dict(time=time.perf_counter() - t0, epochs=ep, best_epoch=best_ep, val=best,
                   curve=dict(train_loss=tl, val_mae=vm, val_mse=vs))


# =========================================================================== FITNESS (cached)
class Evaluator:
    def __init__(self, net, tune, cfg, cache_path):
        self.net, self.d, self.cfg, self.path = net, tune, cfg, cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    r = json.loads(line)
                    self.cache[r["key"]] = r
        itr, ival, ical = tune["idx_train"], tune["idx_val"], tune["idx_cal"]
        assert itr.max() - itr.min() + 1 == len(itr), "training rows must be contiguous"
        ev = np.concatenate([ival, ical])
        self.rng_train = (int(itr.min()), int(itr.max()) + 1)
        self.rng_eval = (int(ev.min()), int(ev.max()) + 1)
        self.reset()

    def reset(self):
        self.keys, self.time, self.n, self.trained = set(), 0.0, 0, 0
        self.trace = []            # fitness of each unique configuration, in order of first use by the current optimizer run

    def _fit_one(self, hp, j):
        """One tuning-stage fit with seed FIT_SEED + 1000*j (cached per seed; j = 0 keeps the old cache key)."""
        key = json.dumps(hp, sort_keys=True) + ("" if j == 0 else f"#s{j}")
        rec = self.cache.get(key)
        if rec is None:
            a, b = self.rng_train
            ea, eb = self.rng_eval
            _, info = fit_model(self.net, hp, self.d["Z"], self.d["y"], a, b, self.cfg["FIT_SEED"] + 1000 * j, self.cfg,
                                val=(ea, eb, self.d["idx_val"]))
            rec = dict(key=key, f=float(info["val"]), time=float(info["time"]),
                       best_epoch=int(info["best_epoch"]), epochs=int(info["epochs"]), curve=info["curve"])
            self.cache[key] = rec
            with open(self.path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self.trained += 1
        return rec

    def hp_eval(self, hp):
        """Fitness = mean over FIT_SEEDS seeds of the validation MAE (scaled) + FIT_LAMBDA * SD over seeds."""
        key = json.dumps(hp, sort_keys=True)
        recs = [self._fit_one(hp, j) for j in range(self.cfg["FIT_SEEDS"])]
        fs = np.array([r["f"] for r in recs])
        sd = float(fs.std(ddof=1)) if len(fs) > 1 else 0.0
        rec = dict(key=key, f=float(fs.mean() + self.cfg["FIT_LAMBDA"] * sd), f_mean=float(fs.mean()), f_sd=sd,
                   f_seeds=fs.tolist(), time=float(sum(r["time"] for r in recs)),
                   best_epoch=int(round(float(np.median([r["best_epoch"] for r in recs])))),
                   epochs=int(round(float(np.mean([r["epochs"] for r in recs])))), curve=recs[0]["curve"])
        if key not in self.keys:
            self.keys.add(key)
            self.time += rec["time"]
            self.n += 1
            self.trace.append(rec["f"])
        return rec

    def __call__(self, x):
        return self.hp_eval(decode(x))["f"]


# =========================================================================== OPTIMIZERS
def stalled(hist, cfg):
    p = cfg["EARLY_PATIENCE"]
    return len(hist) > p and (hist[-1 - p] - hist[-1]) < cfg["EARLY_TOL"]


def say(msg):
    print(msg, flush=True)


def woa_update(X, Xb, t, Tmax, rng, mode, b=1.0):
    """mode 0/1/2: QWOA operator a1/a2/a3 applied to every whale (vector A, C as in Algorithm 1).
    mode 3: standard WOA (scalar A, C; p = 0.5 chooses spiral; otherwise |A| < 1 encircle, else random whale)."""
    N, D = X.shape
    a = 2.0 * (1.0 - t / Tmax)
    Xn = np.empty_like(X)
    for i in range(N):
        l = rng.uniform(-1, 1)
        if mode == 3:
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            op = 1 if rng.random() >= 0.5 else (0 if abs(A) < 1 else 2)
        else:
            A = 2 * a * rng.random(D) - a
            C = 2 * rng.random(D)
            op = mode
        if op == 0:
            Xn[i] = Xb - A * np.abs(C * Xb - X[i])
        elif op == 1:
            Xn[i] = np.abs(Xb - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + Xb
        else:
            Xr = X[rng.integers(N)]
            Xn[i] = Xr - A * np.abs(C * Xr - X[i])
    return np.clip(Xn, 0.0, 1.0)


def pop_sigma(X):
    return float(np.sqrt(np.mean(np.sum((X - X.mean(0)) ** 2, axis=1))))


def qstate(f, X, xb, hist, t, Tmax):
    fb, fw = f.min(), f.max()
    f_norm = (fb - fw) / max(fw, 1e-12)
    df = hist[-1] - hist[-2] if len(hist) > 1 else 0.0
    d_avg = float(np.mean(np.linalg.norm(X - xb, axis=1)))
    e = Q_EDGES
    vals = (("f_norm", f_norm), ("df", df), ("sigma", pop_sigma(X)), ("d_avg", d_avg))
    s = 0
    for k, v in vals:                                   # mixed-radix index over the feature bins
        s = s * (len(e[k]) + 1) + int(np.digitize(v, e[k]))
    return s * T_BINS + min(int(T_BINS * t / Tmax), T_BINS - 1)


def init_eval(ev, X0):
    f = np.array([ev(x) for x in X0])
    i = int(f.argmin())
    return f, X0[i].copy(), float(f[i])


def run_qwoa(ev, rng, X0, cfg, eps_mode="decay"):
    qw, Tmax = QW, cfg["TMAX"]
    X = X0.copy()
    f, xb, fb = init_eval(ev, X)
    hist = [fb]
    Q = np.zeros((n_states(), 3))
    counts = np.zeros(3, int)
    acts, rewards, epss = [], [], []
    s = qstate(f, X, xb, hist, 0, Tmax)
    for t in range(1, Tmax + 1):
        eps = {"decay": qw["eps_min"] + (qw["eps_max"] - qw["eps_min"]) * math.exp(-qw["eps_lambda"] * t),
               "one": 1.0, "zero": 0.0}[eps_mode]
        if rng.random() < eps:
            act = int(rng.integers(3))
        else:
            ties = np.flatnonzero(Q[s] == Q[s].max())
            act = int(rng.choice(ties))
        counts[act] += 1
        acts.append(act)
        epss.append(float(eps))
        Xn = woa_update(X, xb, t, Tmax, rng, act, qw["b"])
        fn = np.array([ev(x) for x in Xn])
        prev = fb
        X, f = Xn, fn
        i = int(f.argmin())
        if f[i] < fb:
            xb, fb = X[i].copy(), float(f[i])
        hist.append(fb)
        s2 = qstate(f, X, xb, hist, t, Tmax)
        dF = (prev - fb) / max(prev, 1e-12)
        Dpen = 0.1 if pop_sigma(X) > qw["sigma_thr"] else -0.2
        R = qw["w1"] * dF + qw["w2"] * Dpen
        rewards.append(float(R))
        alpha = qw["alpha_min"] + (qw["alpha_max"] - qw["alpha_min"]) * math.exp(-qw["alpha_lambda"] * t)
        Q[s, act] += alpha * (R + qw["gamma"] * Q[s2].max() - Q[s, act])
        s = s2
        if stalled(hist, cfg):
            break
    return xb, fb, hist, dict(action_counts=counts.tolist(), q_states_visited=int((np.abs(Q).sum(1) > 0).sum()),
                              action_seq=acts, reward_seq=rewards, epsilon_seq=epss, Q_table=Q.tolist())


def run_woa(ev, rng, X0, cfg):
    Tmax = cfg["TMAX"]
    X = X0.copy()
    f, xb, fb = init_eval(ev, X)
    hist = [fb]
    for t in range(1, Tmax + 1):
        X = woa_update(X, xb, t, Tmax, rng, 3, QW["b"])
        f = np.array([ev(x) for x in X])
        i = int(f.argmin())
        if f[i] < fb:
            xb, fb = X[i].copy(), float(f[i])
        hist.append(fb)
        if stalled(hist, cfg):
            break
    return xb, fb, hist, {}


def run_ga(ev, rng, X0, cfg):
    N, D = X0.shape
    X = X0.copy()
    f, xb, fb = init_eval(ev, X)
    hist = [fb]
    for t in range(1, cfg["TMAX"] + 1):
        def tour():
            idx = rng.integers(0, N, GA["tour_k"])
            return idx[int(np.argmin(f[idx]))]
        par = np.array([tour() for _ in range(N)])
        off = np.empty_like(X)
        for i in range(0, N, 2):
            p1, p2 = X[par[i]], X[par[(i + 1) % N]]
            if rng.random() < GA["pc"]:
                lo, hi = np.minimum(p1, p2), np.maximum(p1, p2)
                d = hi - lo
                c1 = rng.uniform(lo - GA["blx"] * d, hi + GA["blx"] * d)
                c2 = rng.uniform(lo - GA["blx"] * d, hi + GA["blx"] * d)
            else:
                c1, c2 = p1.copy(), p2.copy()
            off[i] = c1
            if i + 1 < N:
                off[i + 1] = c2
        mut = rng.random(off.shape) < (1.0 / D)
        off = np.clip(off + mut * rng.normal(0, GA["sigma"], off.shape), 0.0, 1.0)
        fo = np.array([ev(x) for x in off])
        w = int(fo.argmax())
        off[w], fo[w] = xb, fb                        # elitism
        X, f = off, fo
        i = int(f.argmin())
        if f[i] < fb:
            xb, fb = X[i].copy(), float(f[i])
        hist.append(fb)
        if stalled(hist, cfg):
            break
    return xb, fb, hist, {}


def run_pso(ev, rng, X0, cfg):
    N, D = X0.shape
    Tmax = cfg["TMAX"]
    X = X0.copy()
    V = rng.uniform(-PSO["vmax"], PSO["vmax"], X.shape) * 0.5
    f, xb, fb = init_eval(ev, X)
    pb, pf = X.copy(), f.copy()
    hist = [fb]
    for t in range(1, Tmax + 1):
        w = PSO["w_max"] - (PSO["w_max"] - PSO["w_min"]) * t / Tmax
        V = w * V + PSO["c1"] * rng.random(X.shape) * (pb - X) + PSO["c2"] * rng.random(X.shape) * (xb - X)
        V = np.clip(V, -PSO["vmax"], PSO["vmax"])
        X = np.clip(X + V, 0.0, 1.0)
        f = np.array([ev(x) for x in X])
        better = f < pf
        pb[better], pf[better] = X[better], f[better]
        i = int(f.argmin())
        if f[i] < fb:
            xb, fb = X[i].copy(), float(f[i])
        hist.append(fb)
        if stalled(hist, cfg):
            break
    return xb, fb, hist, {}


def run_rs(ev, rng, X0, cfg):
    """Random search with the same maximum number of evaluations (N x (Tmax+1)), same stopping rule per batch of N."""
    N, D = X0.shape
    f, xb, fb = init_eval(ev, rng.random((N, D)))
    hist = [fb]
    for t in range(1, cfg["TMAX"] + 1):
        for x in rng.random((N, D)):
            fx = ev(x)
            if fx < fb:
                xb, fb = x.copy(), float(fx)
        hist.append(fb)
        if stalled(hist, cfg):
            break
    return xb, fb, hist, {}


def _tpe_hp(tr):
    """Native Optuna parametrisation of the SAME search space as decode() (same grids, same u2 <= u1 rule)."""
    lr_log = tr.suggest_float("lr_log", LR_LOG[0], LR_LOG[1], step=0.05)
    batch = tr.suggest_categorical("batch", BATCH)
    layers = tr.suggest_categorical("layers", LAYERS)
    u1 = tr.suggest_categorical("u1", U1)
    u2 = tr.suggest_categorical("u2", U2)
    drop = tr.suggest_float("dropout", 0.0, DROP_MAX, step=0.05)
    S = tr.suggest_categorical("S", SOPT)
    return dict(lr_log=round(lr_log, 2), batch=batch, layers=layers, u1=u1,
                u2=min(u2, u1) if layers == 2 else 0, dropout=round(drop, 2), S=S)


def _hp_to_params(hp, x):
    return dict(lr_log=hp["lr_log"], batch=hp["batch"], layers=hp["layers"], u1=hp["u1"],
                u2=_pick(np.clip(x[4], 0, 1), U2), dropout=hp["dropout"], S=hp["S"])


def run_tpe(ev, rng, X0, cfg):
    """Optuna TPE with the same budget: the same N initial configurations, then Tmax batches of N trials."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    N = X0.shape[0]
    sampler = optuna.samplers.TPESampler(seed=int(rng.integers(2 ** 31 - 1)), n_startup_trials=N)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    for x in X0:
        study.enqueue_trial(_hp_to_params(decode(x), x))
    best = {"hp": None, "f": float("inf")}

    def one_trial():
        tr = study.ask()
        hp = _tpe_hp(tr)
        fx = ev.hp_eval(hp)["f"]
        study.tell(tr, fx)
        if fx < best["f"]:
            best["hp"], best["f"] = dict(hp), float(fx)

    for _ in range(N):
        one_trial()
    hist = [best["f"]]
    for t in range(1, cfg["TMAX"] + 1):
        for _ in range(N):
            one_trial()
        hist.append(best["f"])
        if stalled(hist, cfg):
            break
    return best["hp"], best["f"], hist, {}


# =========================================================================== INTERVALS AND METRICS
def point_metrics(y, p):
    e = y - p
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e ** 2))),
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
                MAPE_pct=float(np.mean(np.abs(e / y)) * 100))


def conformal_q(scores, alpha):
    n = len(scores)
    return float(np.quantile(scores, min(1.0, math.ceil((n + 1) * (1 - alpha)) / n), method="higher"))


def interval_metrics(y, lo, hi, alpha, months=None):
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    wink = width + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)
    peak = y >= np.quantile(y, 0.9)
    out = dict(PICP=float(cover.mean()), PINAW=float(width.mean() / (y.max() - y.min())),
               Winkler=float(wink.mean()), width_mean_MW=float(width.mean()), PICP_peak10=float(cover[peak].mean()))
    if months is not None:
        out["PICP_by_month"] = [float(cover[months == m].mean()) for m in range(1, 13)]
    return out


def hours_months(times):
    t = times.astype("datetime64[s]")
    hours = ((t - t.astype("datetime64[D]")) / np.timedelta64(1, "h")).astype(int)
    months = (t.astype("datetime64[M]").astype(int) % 12) + 1
    return hours, months


def final_stage(net, hp, best_epoch, tune, fin, seed, cfg, ev):
    # (1) calibration scores: year-1 model (identical to the fitness model, deterministic) on the calibration blocks
    a, b = ev.rng_train
    ea, eb = ev.rng_eval
    M = cfg["FINAL_SEEDS"]
    cal_preds = []
    for j in range(M):        # the calibration predictor is an ensemble of the same size as the final predictor
        m, _ = fit_model(net, hp, tune["Z"], tune["y"], a, b, cfg["FIT_SEED"] + 1000 * j, cfg, val=(ea, eb, tune["idx_val"]))
        cal_preds.append(predict_range(m, tune["Z"].astype(np.float32), ea, eb, hp["S"]))
    pred_all = np.mean(cal_preds, axis=0)
    ical = tune["idx_cal"]
    rng_t = tune["y_max"] - tune["y_min"]
    cal_scores = np.abs(pred_all[ical - ea] - tune["y"][ical]) * rng_t
    cal_hours = hours_months(tune["times"][ical])[0] if "times" in tune else None
    # (2) final model on years 1-2, fixed epochs = best epoch found in tuning, then one forecast of year 3
    a2, b2 = int(fin["idx_train"].min()), int(fin["idx_train"].max()) + 1
    ta, tb = int(fin["idx_test"].min()), int(fin["idx_test"].max()) + 1
    assert tb - ta == len(fin["idx_test"])
    members, infos = [], []
    for j in range(M):
        m2, info = fit_model(net, hp, fin["Z"], fin["y"], a2, b2, seed + 100003 * j, cfg, fixed_epochs=max(1, best_epoch))
        members.append(predict_range(m2, fin["Z"].astype(np.float32), ta, tb, hp["S"]))
        infos.append(info)
    pred = np.mean(members, axis=0)
    rng_f = fin["y_max"] - fin["y_min"]
    y_mw = fin["y"][ta:tb] * rng_f + fin["y_min"]
    p_mw = pred * rng_f + fin["y_min"]
    member_mae = [float(np.mean(np.abs(mp * rng_f + fin["y_min"] - y_mw))) for mp in members]
    res = dict(test=point_metrics(y_mw, p_mw), final_train_time=float(sum(i["time"] for i in infos)),
               final_epochs=infos[0]["epochs"], final_train_loss=infos[0]["train_loss"],
               final_ensemble_size=M, member_test_MAE=member_mae)
    hours, months = hours_months(fin["times"][ta:tb]) if "times" in fin else (None, None)
    for alpha in cfg["ALPHAS"]:
        q = conformal_q(cal_scores, alpha)
        r = interval_metrics(y_mw, p_mw - q, p_mw + q, alpha, months)
        r["q_MW"] = q
        res[f"interval_global_{int(round((1 - alpha) * 100))}"] = r
        if cal_hours is not None:
            qh = np.array([conformal_q(cal_scores[cal_hours == h], alpha) if (cal_hours == h).sum() >= 30 else q
                           for h in range(24)])
            qt = qh[hours]
            res[f"interval_hourly_{int(round((1 - alpha) * 100))}"] = interval_metrics(y_mw, p_mw - qt, p_mw + qt,
                                                                                     alpha, months)
    cal = dict(cal_scores_MW=cal_scores.astype(np.float32),
               cal_hour=(cal_hours if cal_hours is not None else np.full(len(cal_scores), -1)).astype(np.int8))
    return res, p_mw, y_mw, cal


# =========================================================================== RUNNER
def load_stage(path):
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    d["y_min"], d["y_max"] = float(d["y_min"]), float(d["y_max"])
    return d


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def run_one(net, method, run, tune, fin, ev, cfg, outdir, typical_mae):
    nid, mid = NETS.index(net), METHODS.index(method)
    X0 = np.random.default_rng(7919 * run + 13 * nid).random((cfg["N"], DIM))   # same start for every method
    rng = np.random.default_rng(104729 * run + 1009 * nid + mid)
    ev.reset()
    ntrained0 = ev.trained
    t0 = time.perf_counter()
    if method == "DEFAULT":
        rec = ev.hp_eval(DEFAULT_HP)
        hp, best_f, hist, extra = dict(DEFAULT_HP), rec["f"], [rec["f"]], {}
    else:
        runner = {"QWOA": lambda: run_qwoa(ev, rng, X0, cfg, "decay"),
                  "QWOA_eps1": lambda: run_qwoa(ev, rng, X0, cfg, "one"),
                  "QWOA_eps0": lambda: run_qwoa(ev, rng, X0, cfg, "zero"),
                  "WOA": lambda: run_woa(ev, rng, X0, cfg), "GA": lambda: run_ga(ev, rng, X0, cfg),
                  "PSO": lambda: run_pso(ev, rng, X0, cfg), "RS": lambda: run_rs(ev, rng, X0, cfg),
                  "TPE": lambda: run_tpe(ev, rng, X0, cfg)}[method]
        xb, best_f, hist, extra = runner()
        hp = xb if method == "TPE" else decode(xb)
    best_rec = ev.hp_eval(hp)
    fin_res, p_mw, y_mw, cal = final_stage(net, hp, best_rec["best_epoch"], tune, fin, 31 * run + nid + 1, cfg, ev)
    rec = dict(run=run, network=net, method=method, preset=cfg["PRESET"], best_hp=hp,
               best_fitness_scaled=best_f, best_fitness_MW=best_f * (tune["y_max"] - tune["y_min"]),
               fit_seeds=cfg["FIT_SEEDS"], fit_lambda=cfg["FIT_LAMBDA"],
               val_mean_MW=best_rec["f_mean"] * (tune["y_max"] - tune["y_min"]),
               val_seed_sd_MW=best_rec["f_sd"] * (tune["y_max"] - tune["y_min"]),
               best_epoch=best_rec["best_epoch"], history_scaled=hist, iterations=len(hist) - 1,
               n_evals=ev.n, n_trained_now=ev.trained - ntrained0, opt_time_s=ev.time,
               eval_trace_scaled=list(ev.trace), tuning_curve=best_rec.get("curve"),
               wall_time_s=time.perf_counter() - t0, extra=extra,
               qw=dict(QW), q_mode=Q_MODE, q_states=n_states(), **fin_res)
    if typical_mae:
        rec["skill_vs_typical_year"] = 1.0 - fin_res["test"]["MAE"] / typical_mae
    os.makedirs(os.path.join(outdir, "preds"), exist_ok=True)
    np.savez_compressed(os.path.join(outdir, "preds", f"r{run}_{net}_{method}.npz"),
                        pred_MW=p_mw.astype(np.float32), actual_MW=y_mw.astype(np.float32), **cal)
    return jsonable(rec)


def default_dirs():
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/prep_out", "/kaggle/working/results"
    return "prep_out", "results"


def main():
    prep0, out0 = default_dirs()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default=prep0)
    ap.add_argument("--out", default=out0)
    ap.add_argument("--preset", default="pilot", choices=list(PRESETS))
    ap.add_argument("--networks", default="LSTM,BiLSTM")
    ap.add_argument("--methods", default="QWOA,WOA,GA,PSO,RS,DEFAULT")
    ap.add_argument("--runs", type=int, default=1, help="number of independent runs (0..runs-1)")
    ap.add_argument("--first-run", type=int, default=0)
    ap.add_argument("--gpu", default=None, help="GPU index to use (e.g. 0 or 1); default: TensorFlow's choice")
    ap.add_argument("--fit-seeds", type=int, default=COMMON["FIT_SEEDS"], help="seeds averaged in the fitness (cost x this)")
    ap.add_argument("--fit-lambda", type=float, default=COMMON["FIT_LAMBDA"], help="fitness = mean + lambda * SD over the seeds")
    ap.add_argument("--final-seeds", type=int, default=COMMON["FINAL_SEEDS"], help="models averaged in the final forecast")
    ap.add_argument("--qw", default="", help='override QWOA settings, e.g. "alpha_max=0.3,eps_lambda=0.1,gamma=0.9"')
    ap.add_argument("--q-mode", default="coarse", choices=list(Q_BINS), help="Q-table state bins (coarse = 48 states)")
    ap.add_argument("--cache-dir", default=None, help="folder for the fitness cache (share it between output folders)")
    a, _ = ap.parse_known_args()
    global Q_MODE, Q_EDGES, T_BINS
    Q_MODE = a.q_mode
    Q_EDGES, T_BINS = Q_BINS[Q_MODE]
    for kv in filter(None, a.qw.split(",")):
        k, v = kv.split("=")
        assert k.strip() in QW, f"unknown QWOA setting {k}"
        QW[k.strip()] = float(v)
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    cfg = dict(COMMON, **PRESETS[a.preset], PRESET=a.preset, FIT_SEEDS=a.fit_seeds, FIT_LAMBDA=a.fit_lambda,
               FINAL_SEEDS=a.final_seeds)
    os.makedirs(a.out, exist_ok=True)
    tune = load_stage(os.path.join(a.prep, "stage_tune.npz"))
    fin = load_stage(os.path.join(a.prep, "stage_final.npz"))
    typical = None
    bp = os.path.join(a.prep, "baselines_year3.json")
    if os.path.exists(bp):
        typical = json.load(open(bp))["typical_year_profile_y1y2"]["MAE"]
    tf = _tf()
    say(f"TensorFlow {tf.__version__} | devices: {[d.device_type for d in tf.config.list_physical_devices()]} "
        f"| preset={a.preset} N={cfg['N']} Tmax={cfg['TMAX']} | Q states={n_states()} ({Q_MODE}) | QW={QW}")
    nets = a.networks.split(",")
    methods = a.methods.split(",")
    for run in range(a.first_run, a.first_run + a.runs):
        for net in nets:
            res_path = os.path.join(a.out, f"results_{net}.jsonl")
            done = set()
            if os.path.exists(res_path):
                for line in open(res_path):
                    r = json.loads(line)
                    done.add((r["run"], r["network"], r["method"], r["preset"], r.get("fit_seeds", 1),
                              r.get("final_ensemble_size", 1)))
            sig = f"ep{cfg['MAX_EPOCHS']}_pat{cfg['NN_PATIENCE']}_k{cfg['K_ALIGN']}_s{cfg['FIT_SEED']}"   # training settings are part of the cache identity
            cdir = a.cache_dir or a.out
            os.makedirs(cdir, exist_ok=True)
            ev = Evaluator(net, tune, cfg, os.path.join(cdir, f"cache_{net}_{sig}.jsonl"))
            for method in methods:
                if (run, net, method, a.preset, cfg["FIT_SEEDS"], cfg["FINAL_SEEDS"]) in done:
                    say(f"skip run {run} {net} {method} (already done)")
                    continue
                t0 = time.perf_counter()
                rec = run_one(net, method, run, tune, fin, ev, cfg, a.out, typical)
                with open(res_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                i90 = rec.get("interval_global_90", {})
                say(f"run {run} {net:6s} {method:9s} evals={rec['n_evals']:4d} iters={rec['iterations']:3d} "
                    f"opt={rec['opt_time_s'] / 60:6.1f} min | val={rec['best_fitness_MW']:7.1f} MW "
                    f"| test MAE={rec['test']['MAE']:7.1f} MW RMSE={rec['test']['RMSE']:7.1f} "
                    f"| PICP90={i90.get('PICP', float('nan')):.3f} PINAW={i90.get('PINAW', float('nan')):.3f} "
                    f"| {(time.perf_counter() - t0) / 60:.1f} min wall")
    say("done. results in " + a.out)


if __name__ == "__main__":
    main()
