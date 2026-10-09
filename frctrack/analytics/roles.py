"""Per-robot role classification in sliding windows: offensive, defensive, support, idle.

Features are computed per (team, window) from the resampled timeline; v1 scores them with
config weights, v2 is a LightGBM classifier on features + v1 scores trained on hand-labelled windows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from frctrack.analytics.interactions import Timeline
from frctrack.calibration.field import Field
from frctrack.config import RolesConfig

ROLES = ("offensive", "defensive", "support", "idle")
FEATURES = ["opp_half_frac", "own_half_frac", "opp_dist_m", "opp_proximity", "teammate_proximity", "pursuit",
            "interactions_initiated", "own_scoring_frac", "opp_scoring_frac", "source_frac", "cyclicity",
            "zone_transitions", "path_ratio", "mean_speed", "coast_frac"]


def _in_zone(field: Field, xy: np.ndarray, alliance: str, kind: str) -> np.ndarray:
    return np.array([np.isfinite(p).all() and field.in_zone(p, alliance, kind) for p in xy])


def window_features(tl: Timeline, field: Field, interactions: pd.DataFrame, cfg: RolesConfig) -> pd.DataFrame:
    hz = 1.0 / (tl.t[1] - tl.t[0]) if len(tl.t) > 1 else 10.0
    w = int(round(cfg.window_s * hz))
    step = max(1, int(round(w * (1 - cfg.overlap))))
    n = len(tl.teams)
    vel = np.full_like(tl.pos, np.nan)
    vel[1:-1] = (tl.pos[2:] - tl.pos[:-2]) * hz / 2
    rows = []
    zone_cache = {}
    for k in range(n):
        a = tl.alliances[k]
        opp = "blue" if a == "red" else "red"
        zone_cache[k] = {"own_scoring": _in_zone(field, tl.pos[:, k], a, "scoring"),
                         "opp_scoring": _in_zone(field, tl.pos[:, k], opp, "scoring"),
                         "source": _in_zone(field, tl.pos[:, k], a, "source")}
    for s in range(0, max(1, len(tl.t) - w + 1), step):
        e = s + w
        for k in range(n):
            p = tl.pos[s:e, k]
            ok = np.isfinite(p).all(axis=1)
            if ok.mean() < 0.5:
                continue
            a = tl.alliances[k]
            opps = [j for j in range(n) if tl.alliances[j] != a]
            mates = [j for j in range(n) if j != k and tl.alliances[j] == a]
            own_half = np.array([field.own_half(x, a) for x in p[ok, 0]])
            d_opp = np.full(len(p), np.nan)
            dir_opp = np.full((len(p), 2), np.nan)
            if opps:
                dd = np.stack([np.linalg.norm(tl.pos[s:e, j] - p, axis=1) for j in opps], axis=1)
                dd = np.where(np.isfinite(dd), dd, np.inf)
                jmin = dd.argmin(axis=1)
                d_opp = dd[np.arange(len(p)), jmin]
                target = np.stack([tl.pos[s + i, opps[jmin[i]]] for i in range(len(p))])
                dir_opp = target - p
            d_opp[~np.isfinite(d_opp)] = np.nan
            d_mate = np.full(len(p), np.nan)
            if mates:
                dm = np.stack([np.linalg.norm(tl.pos[s:e, j] - p, axis=1) for j in mates], axis=1)
                d_mate = np.where(np.isfinite(dm), dm, np.inf).min(axis=1)
                d_mate[~np.isfinite(d_mate)] = np.nan
            v = vel[s:e, k]
            speed = np.linalg.norm(v, axis=1)
            moving = np.isfinite(speed) & (speed > cfg.idle_speed_mps) & np.isfinite(dir_opp).all(axis=1)
            cos = np.sum(v[moving] * dir_opp[moving], axis=1) / (speed[moving] * np.linalg.norm(dir_opp[moving], axis=1) + 1e-9)
            zc = {kz: z[s:e] for kz, z in zone_cache[k].items()}
            label = np.where(zc["own_scoring"], 1, np.where(zc["source"], 2, 0))[ok]
            seq = [x for x in label if x]
            transitions = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
            pp = p[ok]
            path = float(np.sum(np.linalg.norm(np.diff(pp, axis=0), axis=1))) if len(pp) > 1 else 0.0
            net = float(np.linalg.norm(pp[-1] - pp[0])) if len(pp) > 1 else 0.0
            t0, t1 = float(tl.t[s]), float(tl.t[min(e, len(tl.t)) - 1])
            team = tl.teams[k]
            initiated = 0
            if len(interactions):
                ev = interactions[(interactions["start_s"] >= t0) & (interactions["start_s"] <= t1) &
                                  ((interactions["team_a"] == team) | (interactions["team_b"] == team))]
                for x in ev.itertuples():
                    other = x.team_b if x.team_a == team else x.team_a
                    initiated += int(_pursuit_at(tl, vel, k, tl.teams.index(other), x.start_s) >
                                     _pursuit_at(tl, vel, tl.teams.index(other), k, x.start_s))
            rows.append({
                "team": team, "alliance": a, "t0": round(t0, 2), "t1": round(t1, 2),
                "opp_half_frac": float(1 - own_half.mean()), "own_half_frac": float(own_half.mean()),
                "opp_dist_m": float(np.nanmean(d_opp)) if np.isfinite(d_opp).any() else 10.0,
                "opp_proximity": float(np.nanmean(np.exp(-np.nan_to_num(d_opp, nan=10.0) / 2.0))),
                "teammate_proximity": float(np.nanmean(np.exp(-np.nan_to_num(d_mate, nan=10.0) / 2.0))),
                "pursuit": float(np.mean(cos)) if len(cos) else 0.0,
                "interactions_initiated": float(initiated),
                "own_scoring_frac": float(zc["own_scoring"][ok].mean()), "opp_scoring_frac": float(zc["opp_scoring"][ok].mean()),
                "source_frac": float(zc["source"][ok].mean()),
                "zone_transitions": float(transitions),
                "path_ratio": net / path if path > 1e-6 else 1.0,
                "cyclicity": float(min(1.0, transitions / 3.0) * 0.5 + (1 - (net / path if path > 1e-6 else 1.0)) * 0.5),
                "mean_speed": float(np.nanmean(speed)) if np.isfinite(speed).any() else 0.0,
                # Undetected robots coast in place: stillness then says nothing about the robot.
                "coast_frac": float(tl.coasting[s:e, k][ok].mean()) if tl.coasting is not None else 0.0,
            })
    return pd.DataFrame(rows)


def _pursuit_at(tl: Timeline, vel: np.ndarray, k: int, j: int, t: float) -> float:
    i = int(np.clip(np.searchsorted(tl.t, t), 0, len(tl.t) - 1))
    v, d = vel[i, k], tl.pos[i, j] - tl.pos[i, k]
    if not (np.isfinite(v).all() and np.isfinite(d).all()) or np.linalg.norm(v) < 1e-6:
        return 0.0
    return float(v @ d / (np.linalg.norm(v) * np.linalg.norm(d) + 1e-9))


def v1_scores(feats: pd.DataFrame, cfg: RolesConfig) -> pd.DataFrame:
    """Weighted rule scores per role (normalised features), idle by speed threshold."""
    norm = feats.copy()
    norm["interactions_initiated"] = np.clip(norm["interactions_initiated"] / 2.0, 0, 1)
    out = pd.DataFrame(index=feats.index)
    for role, weights in (cfg.weights or {}).items():
        out[f"score_{role}"] = sum(wt * norm[f] for f, wt in weights.items())
    return out


def is_idle(feats: pd.DataFrame, cfg: RolesConfig) -> pd.Series:
    """Slow while actually detected (an undetected robot coasts in place, which is not idleness)."""
    return (feats["mean_speed"] < cfg.idle_speed_mps) & (feats["coast_frac"] <= cfg.idle_max_coast)


def v1_predict(feats: pd.DataFrame, cfg: RolesConfig) -> pd.Series:
    sc = v1_scores(feats, cfg)
    role = sc.idxmax(axis=1).str.replace("score_", "", regex=False)
    role[is_idle(feats, cfg)] = "idle"
    return role


def _design(feats: pd.DataFrame, cfg: RolesConfig, cols: list[str]) -> pd.DataFrame:
    return pd.concat([feats[cols], v1_scores(feats, cfg)], axis=1)


def v2_predict(feats: pd.DataFrame, cfg: RolesConfig, model_path: Path, extra: list[str] | None = None) -> pd.Series:
    """LightGBM over the active roles; idle by the rule."""
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(model_path))
    classes = json.loads((model_path.parent / "classes.json").read_text())
    role = pd.Series([classes[i] for i in booster.predict(_design(feats, cfg, FEATURES + list(extra or [])))
                      .argmax(axis=1)], index=feats.index)
    role[is_idle(feats, cfg)] = "idle"
    return role


def train_v2(feats: pd.DataFrame, labels: pd.Series, groups: pd.Series, cfg: RolesConfig, out_dir: Path,
             seeds: tuple[int, ...] = (0, 1, 2), extra: list[str] | None = None) -> dict:
    """LightGBM (features + v1 scores) over the active roles (idle is a rule in both v1 and v2), compared
    with v1 by grouped (per match) cross-validation; macro-F1 over all labelled roles, mean over seeds."""
    import lightgbm as lgb
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold

    cols = FEATURES + list(extra or [])
    feats, y_names, groups = feats.reset_index(drop=True), labels.reset_index(drop=True), groups.reset_index(drop=True)
    X = _design(feats, cfg, cols)
    all_classes = [r for r in ROLES if r in set(y_names)]
    active = y_names != "idle"
    classes = [r for r in all_classes if r != "idle"]
    y = y_names.map({c: i for i, c in enumerate(classes)})

    def params(seed: int) -> dict:
        return {"objective": "multiclass", "num_class": len(classes), "learning_rate": 0.05, "num_leaves": 15,
                "min_data_in_leaf": 5, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
                "lambda_l2": 1.0, "verbose": -1, "seed": seed}

    idle = is_idle(feats, cfg).to_numpy()
    n_groups = groups.nunique()
    f1s = []
    for seed in seeds:
        pred = np.empty(len(y_names), dtype=object)
        for tr, te in GroupKFold(n_splits=min(5, n_groups)).split(X, y_names, groups):
            tr = tr[active.to_numpy()[tr]]
            b = lgb.train(params(seed), lgb.Dataset(X.iloc[tr], y.iloc[tr].astype(int)), num_boost_round=200)
            pred[te] = [classes[i] for i in b.predict(X.iloc[te]).argmax(axis=1)]
        pred[idle] = "idle"
        f1s.append(f1_score(y_names, pred, average="macro", labels=all_classes))
    pred_v1 = v1_predict(feats, cfg).to_numpy()
    f1_v1 = f1_score(y_names, pred_v1, average="macro", labels=all_classes)
    booster = lgb.train(params(seeds[0]), lgb.Dataset(X[active], y[active].astype(int)), num_boost_round=200)
    out_dir.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out_dir / "model.txt"))
    (out_dir / "classes.json").write_text(json.dumps(classes))
    metrics = {"n_windows": int(len(y_names)), "n_matches": int(n_groups), "macro_f1_v1": float(f1_v1),
               "macro_f1_v2_cv": float(np.mean(f1s)), "macro_f1_v2_cv_seeds": [float(f) for f in f1s],
               "class_counts": y_names.value_counts().to_dict(), "features": cols}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def summarize(windows: pd.DataFrame) -> pd.DataFrame:
    pct = windows.groupby("team")["role"].value_counts(normalize=True).unstack(fill_value=0.0)
    for r in ROLES:
        if r not in pct.columns:
            pct[r] = 0.0
    pct = pct[list(ROLES)] * 100
    active = pct.drop(columns="idle")
    pct["summary"] = np.where(pct["idle"] > 50, "idle", active.idxmax(axis=1))
    return pct.round(1).reset_index()


def timeline_png(windows: pd.DataFrame, out: Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"offensive": "#2f9e44", "defensive": "#e8590c", "support": "#1c7ed6", "idle": "#adb5bd"}
    teams = list(windows.drop_duplicates("team").sort_values(["alliance", "team"])["team"])
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(teams) + 1.2), dpi=130)
    for i, team in enumerate(teams):
        for w in windows[windows["team"] == team].itertuples():
            ax.barh(i, w.t1 - w.t0, left=w.t0, color=colors[w.role], height=0.7, linewidth=0)
    alliance = dict(zip(windows["team"], windows["alliance"]))
    ax.set_yticks(range(len(teams)), [f"{t} ({alliance[t][0].upper()})" for t in teams])
    ax.set_xlabel("match time (s)")
    ax.invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, colors.keys(), ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25 if len(teams) > 3 else -0.4),
              frameon=False)
    ax.set_title(title or "Role timeline")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def teleop_points(score_breakdown: dict, alliance: str) -> float | None:
    sb = (score_breakdown or {}).get(alliance) or {}
    for k in ("totalTeleopPoints", "teleopPoints"):
        if k in sb:
            return float(sb[k])
    if "totalPoints" in sb:
        return float(sb["totalPoints"]) - float(sb.get("totalAutoPoints", sb.get("autoPoints", 0)))
    return None


def validate_against_scores(runs: list[tuple[str, pd.DataFrame, dict]]) -> dict:
    """Spearman correlation between alliance-summed offensive time (s) and alliance teleop points.
    Also within each match (controls for event, season scale and tracking coverage): red minus blue
    offensive share of the alliance's role windows vs red minus blue teleop points.
    `runs`: (match_key, roles windows, TBA match JSON with score_breakdown)."""
    from scipy.stats import spearmanr

    xs, ys, dx, dy = [], [], [], []
    for _, w, match in runs:
        if not len(w):
            continue
        step = float((w["t1"] - w["t0"]).median())
        share, pts_of = {}, {}
        for alliance in ("red", "blue"):
            pts = teleop_points(match.get("score_breakdown"), alliance)
            if pts is None:
                continue
            a = w[w["alliance"] == alliance]
            off = a[a["role"] == "offensive"]
            xs.append(len(off) * step / 2)          # windows overlap 50%
            ys.append(pts)
            if len(a):
                share[alliance], pts_of[alliance] = len(off) / len(a), pts
        if len(share) == 2:
            dx.append(share["red"] - share["blue"])
            dy.append(pts_of["red"] - pts_of["blue"])
    if len(xs) < 4:
        return {"n_alliances": len(xs), "spearman": None, "p": None}
    r, p = spearmanr(xs, ys)
    out = {"n_alliances": len(xs), "spearman": float(r), "p": float(p)}
    if len(dx) >= 4:
        rw, pw = spearmanr(dx, dy)
        out.update({"n_matches": len(dx), "within_match_spearman": float(rw), "within_match_p": float(pw),
                    "sign_agreement": float(np.mean(np.sign(dx) == np.sign(dy)))})
    return out
