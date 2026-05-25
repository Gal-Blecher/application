"""
Basketball Model Debugger
=========================
Pick a team → pick a game → scrub to any moment → swap players → inspect predictions.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import yaml

# ─── Paths ────────────────────────────────────────────────────────────────────

ML_REPO  = Path("/Users/galblecher/Desktop/repos/basketball_simulator_demo")
DATA_DIR = ML_REPO / "data"
sys.path.insert(0, str(ML_REPO))


CKPT_DIR = ML_REPO / "checkpoints" / "best_competitive_20260524_183415"

# ─── Feature / context definitions (must match training exactly) ──────────────

_POSITION_ORDINAL = {
    "G": 1, "G-F": 2, "F-G": 3, "F": 4, "F-C": 5, "C-F": 6, "C": 7,
}

FEATURE_NAMES = [
    "height_inches", "weight_lbs", "position_ordinal",
    "min_avg20",
    "pts_avg20", "fg_pct_avg20",
    "fg3m_avg20", "fg3_pct_avg20",
    "ast_avg20", "tov_avg20",
    "plus_minus_avg20",
    "pts_avg3", "fg_pct_avg3", "plus_minus_avg3",
    "nba_experience",
    "usage_rate", "true_shooting_pct", "pie_score",
    "off_rating", "def_rating", "net_rating",
    "screen_assists", "deflections", "contested_shots", "clutch_net_rating",
    "scoring_focus", "playmaking_focus", "defensive_reputation",
    "selfishness_score", "clutch_reputation", "leadership_score",
    "durability_concern", "text_feature_quality",
]
assert len(FEATURE_NAMES) == 33

CONTEXT_NAMES = [
    "score_diff", "score_momentum_3m", "score_momentum_5m",
    "period", "home_team_fouls_qtr", "away_team_fouls_qtr", "abs_seconds",
    "home_lineup_net_rating", "away_lineup_net_rating",
    "home_def_rating", "away_def_rating", "team_pm_diff", "team_pts_diff",
]
CONTEXT_SCALE = {
    "score_diff": 30.0, "score_momentum_3m": 15.0, "score_momentum_5m": 15.0,
    "period": 6.0, "home_team_fouls_qtr": 5.0, "away_team_fouls_qtr": 5.0,
    "abs_seconds": 3600.0,
    "home_lineup_net_rating": 5.0, "away_lineup_net_rating": 5.0,
    "home_def_rating": 115.0, "away_def_rating": 115.0,
    "team_pm_diff": 5.0, "team_pts_diff": 3.0,
}

CONST_DIV    = {"min_avg20": 48.0, "position_ordinal": 7.0}
ZSCORE_FEATS = {"height_inches", "weight_lbs", "plus_minus_avg20", "plus_minus_avg3"}

SEASON_COLS = [
    "usage_rate", "true_shooting_pct", "pie_score",
    "off_rating", "def_rating", "net_rating",
    "screen_assists", "deflections", "contested_shots", "clutch_net_rating",
]
TEXT_COLS = [
    "scoring_focus", "playmaking_focus", "defensive_reputation",
    "selfishness_score", "clutch_reputation", "leadership_score", "durability_concern",
]
ROLLING_COLS = [
    "min_avg20", "pts_avg20", "fg_pct_avg20", "fg3m_avg20", "fg3_pct_avg20",
    "ast_avg20", "tov_avg20", "plus_minus_avg20",
    "pts_avg3", "fg_pct_avg3", "plus_minus_avg3",
]

SLOT_LABELS = ["Guard 1", "Guard 2", "Forward 1", "Forward 2", "Center"]
SLOT_POS    = ["G",       "G",       "F",         "F",         "C"      ]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _safe_float(val, default=0.0) -> float:
    try:
        v = float(val)
        return v if not np.isnan(v) else default
    except (TypeError, ValueError):
        return default


def _norm_pos(raw) -> str:
    s = str(raw).strip().upper() if raw is not None else ""
    if s in ("NAN", "NONE", ""):
        return ""
    first = s.split("-")[0].strip()[:1]
    return first if first in {"G", "F", "C"} else ""


def _clock_to_secs(clock_str: str) -> int:
    """'11:30' → 690"""
    try:
        m, s = clock_str.split(":")
        return int(m) * 60 + int(s)
    except Exception:
        return 0


# ─── Cached data loading ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model and feature cache...")
def load_bundle():
    try:
        from src.model import BasketballTransformer
    except ImportError as e:
        return None, f"Cannot import model: {e}"

    try:
        ckpt_path = CKPT_DIR / "best.pt"
        saved     = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(saved, dict) or "model_state_dict" not in saved:
            return None, "Unexpected checkpoint format"

        dropout = 0.0
        cfg_path = CKPT_DIR / "config.yaml"
        if cfg_path.exists():
            dropout = yaml.safe_load(cfg_path.read_text()).get("model", {}).get("dropout", 0.0)

        model = BasketballTransformer(
            n_player_features    = saved["n_player_features"],
            n_context_features   = saved["n_context_features"],
            embed_dim            = saved["embed_dim"],
            num_heads            = saved["num_heads"],
            num_self_attn_layers = saved["num_self_attn_layers"],
            mlp_hidden           = saved["mlp_hidden"],
            dropout              = dropout,
        )
        model.load_state_dict(saved["model_state_dict"])
        model.eval()

        ckpt_feats = saved.get("player_feature_names", [])
        if ckpt_feats and ckpt_feats != FEATURE_NAMES:
            return None, f"Feature mismatch!\nCheckpoint: {ckpt_feats}\nApp: {FEATURE_NAMES}"

        ckpt_info = {
            "path":         str(ckpt_path),
            "val_accuracy": saved.get("val_accuracy"),
            "val_loss":     saved.get("val_loss"),
            "epoch":        saved.get("epoch"),
            "task":         saved.get("task"),
            "arch":         f"embed={saved['embed_dim']} heads={saved['num_heads']} "
                            f"layers={saved['num_self_attn_layers']} mlp={saved['mlp_hidden']}",
        }
    except Exception as e:
        return None, f"Checkpoint error: {e}"

    zscore: dict = {}
    sp = DATA_DIR / "processed" / "scaler_params.json"
    if sp.exists():
        zscore = json.loads(sp.read_text()).get("zscore", {})

    cache = _build_feature_cache()
    return {"model": model, "cache": cache, "zscore": zscore, "info": ckpt_info}, None


def _build_feature_cache() -> dict[int, dict[str, float]]:
    cache: dict[int, dict[str, float]] = {}

    season_by_pid: dict[int, dict] = {}
    mp = DATA_DIR / "raw" / "player_season_metrics.parquet"
    if mp.exists():
        mdf = pd.read_parquet(mp)
        if "season" in mdf.columns:
            mdf = mdf.sort_values("season").groupby("player_id").last().reset_index()
        for _, row in mdf.iterrows():
            pid = int(row["player_id"])
            season_by_pid[pid] = {c: _safe_float(row.get(c)) for c in SEASON_COLS}

    text_by_pid: dict[int, dict] = {}
    tp = DATA_DIR / "raw" / "player_text_features.parquet"
    if tp.exists():
        for _, row in pd.read_parquet(tp).iterrows():
            pid = int(row["player_id"])
            text_by_pid[pid] = {c: _safe_float(row.get(c), 0.5) for c in TEXT_COLS}

    scaled_dir = DATA_DIR / "processed" / "scaled"
    for fpath in scaled_dir.glob("*.parquet"):
        try:
            pid = int(fpath.stem)
        except ValueError:
            continue
        try:
            df = pd.read_parquet(fpath)
        except Exception:
            continue
        if df.empty:
            continue
        if "game_date" in df.columns:
            df = df.sort_values("game_date")
        last = df.iloc[-1]

        feats: dict[str, float] = {c: _safe_float(last.get(c)) for c in ROLLING_COLS}
        feats["height_inches"] = _safe_float(last.get("height_inches"), 78.0)
        feats["weight_lbs"]    = _safe_float(last.get("weight_lbs"), 220.0)

        pos_raw = last.get("position")
        pos_str = (
            str(pos_raw).strip().upper()
            if pos_raw is not None and not (isinstance(pos_raw, float) and np.isnan(pos_raw))
            else "F"
        )
        feats["position_ordinal"] = float(_POSITION_ORDINAL.get(pos_str, 4))

        draft_raw = last.get("draft_year")
        try:
            draft_year = int(float(draft_raw))
        except (TypeError, ValueError):
            draft_year = 2010
        feats["nba_experience"] = float(np.clip(2024 - draft_year, 0.0, 30.0))

        feats.update(season_by_pid.get(pid, {c: 0.0 for c in SEASON_COLS}))
        feats.update(text_by_pid.get(pid, {c: 0.5 for c in TEXT_COLS}))
        feats["text_feature_quality"] = 0.0

        cache[pid] = feats

    return cache


@st.cache_data(show_spinner="Loading player pool...")
def load_players() -> pd.DataFrame:
    df = pd.read_parquet(
        DATA_DIR / "raw" / "players_static.parquet",
        columns=["player_id", "full_name", "position", "team_abbreviation"],
    )
    df["pos"] = df["position"].apply(_norm_pos)
    df = df[df["pos"].isin(["G", "F", "C"])].copy()
    valid_pids = {int(p.stem) for p in (DATA_DIR / "processed" / "scaled").glob("*.parquet")}
    df = df[df["player_id"].isin(valid_pids)].copy()
    return df.sort_values("full_name").reset_index(drop=True)


@st.cache_data(show_spinner="Loading ground truth labels...")
def load_gt_lookup() -> dict:
    """Return {(game_id, abs_seconds): score_diff_change} from the full dataset."""
    df = pd.read_parquet(
        DATA_DIR / "processed" / "dataset.parquet",
        columns=["game_id", "abs_seconds", "score_diff_change"],
    )
    return {(row.game_id, int(row.abs_seconds)): int(row.score_diff_change)
            for row in df.itertuples(index=False)}


@st.cache_data(show_spinner="Building game index...")
def load_game_index() -> pd.DataFrame:
    """One row per game: game_id, game_date, home_team, away_team."""
    gl = pd.read_parquet(
        DATA_DIR / "raw" / "player_game_logs.parquet",
        columns=["game_id", "game_date", "matchup", "is_home"],
    )
    # Home-team rows have matchup format "HOME vs. AWAY"
    home_gl = gl[gl["is_home"] & gl["matchup"].str.contains(r" vs\. ", na=False)]
    home_gl = home_gl.drop_duplicates("game_id").copy()
    home_gl["home_team"] = home_gl["matchup"].str.split(" vs. ").str[0].str.strip()
    home_gl["away_team"] = home_gl["matchup"].str.split(" vs. ").str[1].str.strip()

    lineup_ids = {p.stem for p in (DATA_DIR / "raw" / "game_lineups").glob("*.parquet")}
    home_gl = home_gl[home_gl["game_id"].isin(lineup_ids)].copy()
    home_gl["game_date"] = pd.to_datetime(home_gl["game_date"]).dt.date
    return (
        home_gl[["game_id", "game_date", "home_team", "away_team"]]
        .sort_values("game_date", ascending=False)
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def load_game_lineup(game_id: str) -> pd.DataFrame:
    path = DATA_DIR / "raw" / "game_lineups" / f"{game_id}.parquet"
    df   = pd.read_parquet(path)
    return df.sort_values("abs_seconds").reset_index(drop=True)


# ─── Slot assignment ──────────────────────────────────────────────────────────

def assign_to_slots(pids: list, pid_to_pos: dict, pool_pids_by_pos: dict) -> list:
    """
    Assign 5 player IDs from a real lineup to [G, G, F, F, C] slots.
    Falls back to the first available player in the pool if a pid is missing.
    """
    def get_pos(pid):
        return pid_to_pos.get(int(pid), None)

    guards  = [p for p in pids if get_pos(p) == "G"]
    fwds    = [p for p in pids if get_pos(p) == "F"]
    centers = [p for p in pids if get_pos(p) == "C"]
    others  = [p for p in pids if get_pos(p) not in ("G", "F", "C")]

    slots  = [None] * 5
    pool_g = list(guards)
    pool_f = list(fwds)
    pool_c = list(centers)
    pool_o = list(others)

    # Primary slots
    for i in range(2):
        if pool_g: slots[i] = int(pool_g.pop(0))
    for i in range(2, 4):
        if pool_f: slots[i] = int(pool_f.pop(0))
    if pool_c:
        slots[4] = int(pool_c.pop(0))

    # Overflow into nearest unfilled slot
    overflow = [int(p) for p in (pool_g + pool_f + pool_c + pool_o)]
    for i in range(5):
        if slots[i] is None and overflow:
            slots[i] = overflow.pop(0)

    # Last resort: fill missing slots from the position pool
    for i, (slot, pos) in enumerate(zip(slots, SLOT_POS)):
        if slot is None:
            fallback = pool_pids_by_pos.get(pos, [])
            slots[i] = fallback[0] if fallback else None

    return slots


# ─── Normalization ────────────────────────────────────────────────────────────

def _normalize(feat: str, raw: float, side: str, slot: int, zscore: dict) -> float:
    if feat in CONST_DIV:
        return raw / CONST_DIV[feat]
    if feat in ZSCORE_FEATS:
        key    = f"{side}_p{slot}_{feat}"
        params = zscore.get(key)
        if params and params["std"] > 1e-8:
            return float(np.clip((raw - params["mean"]) / params["std"], -5.0, 5.0))
    return raw


# ─── Inference ────────────────────────────────────────────────────────────────

def _build_player_tensors(pids, side, cache, zscore):
    raw_rows, norm_rows = [], []
    for slot_idx, pid in enumerate(pids):
        feats    = cache.get(pid, {})
        slot     = slot_idx + 1
        raw_vec  = np.array([feats.get(f, 0.0) for f in FEATURE_NAMES], dtype=np.float32)
        norm_vec = np.array(
            [_normalize(f, feats.get(f, 0.0), side, slot, zscore) for f in FEATURE_NAMES],
            dtype=np.float32,
        )
        raw_rows.append(raw_vec)
        norm_rows.append(norm_vec)
    raw_mat  = np.stack(raw_rows)
    norm_mat = np.stack(norm_rows)
    return torch.from_numpy(norm_mat), raw_mat, norm_mat


def _build_context_tensor(ctx, home_pids, away_pids, cache):
    period  = int(ctx["period"])
    clock   = int(ctx["clock"])
    abs_sec = float((period - 1) * 720 + max(0, 720 - clock))

    def avg(pids, feat):
        vals = [cache.get(p, {}).get(feat, 0.0) for p in pids]
        return float(np.mean(vals)) if vals else 0.0

    h_def = avg(home_pids, "def_rating") or 108.0
    a_def = avg(away_pids, "def_rating") or 108.0

    raw_ctx = {
        "score_diff":             float(ctx["home_score"] - ctx["away_score"]),
        "score_momentum_3m":      0.0,
        "score_momentum_5m":      0.0,
        "period":                 float(period),
        "home_team_fouls_qtr":    float(ctx["home_fouls"]),
        "away_team_fouls_qtr":    float(ctx["away_fouls"]),
        "abs_seconds":            abs_sec,
        "home_lineup_net_rating": avg(home_pids, "net_rating"),
        "away_lineup_net_rating": avg(away_pids, "net_rating"),
        "home_def_rating":        h_def,
        "away_def_rating":        a_def,
        "team_pm_diff":           avg(home_pids, "plus_minus_avg20") - avg(away_pids, "plus_minus_avg20"),
        "team_pts_diff":          avg(home_pids, "pts_avg20") - avg(away_pids, "pts_avg20"),
    }
    scaled = np.array([raw_ctx[k] / CONTEXT_SCALE[k] for k in CONTEXT_NAMES], dtype=np.float32)
    return torch.from_numpy(scaled), raw_ctx


def run_inference(bundle, home_pids, away_pids, ctx) -> dict:
    model  = bundle["model"]
    cache  = bundle["cache"]
    zscore = bundle["zscore"]

    # Sort by plus_minus_avg20 desc → slot assignment (matches training)
    home_sorted = sorted(home_pids, key=lambda p: cache.get(p, {}).get("plus_minus_avg20", 0.0), reverse=True)
    away_sorted = sorted(away_pids, key=lambda p: cache.get(p, {}).get("plus_minus_avg20", 0.0), reverse=True)

    home_t, home_raw, home_norm = _build_player_tensors(home_sorted, "home", cache, zscore)
    away_t, away_raw, away_norm = _build_player_tensors(away_sorted, "away", cache, zscore)
    ctx_t,  raw_ctx             = _build_context_tensor(ctx, home_sorted, away_sorted, cache)

    batch = {
        "home_players": home_t.unsqueeze(0),
        "away_players": away_t.unsqueeze(0),
        "context":      ctx_t.unsqueeze(0),
    }
    with torch.no_grad():
        logit = bundle["model"](batch).item()

    prob      = float(torch.sigmoid(torch.tensor(logit)))
    diff_pred = (prob - 0.5) * 12.0

    with torch.no_grad():
        h = model._encode(home_t.unsqueeze(0))
        a = model._encode(away_t.unsqueeze(0))
        h, _ = model._run_self_attn_stack(h)
        a, _ = model._run_self_attn_stack(a)
        h, _ = model._cross_attend(h, a)
        a, _ = model._cross_attend(a, h)
        h_attn = F.softmax(model.pool_gate(h), dim=1).squeeze().tolist()
        a_attn = F.softmax(model.pool_gate(a), dim=1).squeeze().tolist()

    if isinstance(h_attn, float): h_attn = [h_attn] * 5
    if isinstance(a_attn, float): a_attn = [a_attn] * 5

    return {
        "logit":         round(logit, 4),
        "home_win_prob": round(prob, 4),
        "diff_pred":     round(diff_pred, 2),
        "home_attn":     h_attn,
        "away_attn":     a_attn,
        "home_sorted":   home_sorted,
        "away_sorted":   away_sorted,
        "home_raw":      home_raw,
        "home_norm":     home_norm,
        "away_raw":      away_raw,
        "away_norm":     away_norm,
        "raw_ctx":       raw_ctx,
        "ctx_scaled":    [float(ctx_t[i]) for i in range(len(CONTEXT_NAMES))],
    }


# ─── App ──────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Basketball Debugger", layout="wide")
st.title("Basketball Model Debugger")

bundle, err = load_bundle()
if err:
    st.error(err)
    st.stop()

players_df = load_players()
game_index = load_game_index()
gt_lookup  = load_gt_lookup()

info     = bundle["info"]
n_cached = len(bundle["cache"])
st.caption(
    f"**{Path(info['path']).parent.name}** · task={info['task']} · "
    f"acc={info['val_accuracy']:.3f} · {info['arch']} · {n_cached} players cached"
)

pid_to_name = dict(zip(players_df["player_id"], players_df["full_name"]))
pid_to_pos  = dict(zip(players_df["player_id"], players_df["pos"]))
all_pids    = players_df["player_id"].tolist()
pool_by_pos = {
    "G": players_df[players_df["pos"] == "G"]["player_id"].tolist(),
    "F": players_df[players_df["pos"] == "F"]["player_id"].tolist(),
    "C": players_df[players_df["pos"] == "C"]["player_id"].tolist(),
}

# ── Sidebar: team → game → moment ─────────────────────────────────────────────

st.sidebar.header("Select Game")

all_teams = sorted(set(game_index["home_team"]) | set(game_index["away_team"]))
default_team_idx = all_teams.index("LAL") if "LAL" in all_teams else 0
team = st.sidebar.selectbox("Team", all_teams, index=default_team_idx)

team_games = game_index[
    (game_index["home_team"] == team) | (game_index["away_team"] == team)
].copy()
team_games["label"] = (
    team_games["game_date"].astype(str) + "  —  " +
    team_games["home_team"] + " vs. " + team_games["away_team"]
)
if team_games.empty:
    st.sidebar.warning("No games with lineup data for this team.")
    st.stop()

sel_game_label = st.sidebar.selectbox("Game", team_games["label"].tolist())
sel_game_row   = team_games[team_games["label"] == sel_game_label].iloc[0]
game_id        = sel_game_row["game_id"]
home_team      = sel_game_row["home_team"]
away_team      = sel_game_row["away_team"]

timeline = load_game_lineup(game_id)

timeline["moment_label"] = (
    "Q" + timeline["period"].astype(str) + "  " +
    timeline["clock_str"].astype(str) + "   " +
    home_team + " " + timeline["home_score"].astype(str) +
    " — " + timeline["away_score"].astype(str) + " " + away_team
)
moment_labels = timeline["moment_label"].tolist()

sel_moment = st.sidebar.select_slider(
    "Moment", options=moment_labels,
    value=moment_labels[0],  # start of game
)
sel_row = timeline[timeline["moment_label"] == sel_moment].iloc[0]

# ── Sync lineups and context when game/moment changes ─────────────────────────

moment_key = f"{game_id}__{sel_moment}"
if st.session_state.get("_moment_key") != moment_key:
    st.session_state["_moment_key"] = moment_key

    # Parse clock: clock_str is "MM:SS" remaining in current quarter
    clock_str   = str(sel_row["clock_str"])
    clock_parts = clock_str.split(":")
    ctx_min     = int(clock_parts[0]) if len(clock_parts) == 2 else 12
    ctx_sec     = int(clock_parts[1]) if len(clock_parts) == 2 else 0

    st.session_state["ctx_period"]     = int(sel_row["period"])
    st.session_state["ctx_clock_min"]  = ctx_min
    st.session_state["ctx_clock_sec"]  = ctx_sec
    st.session_state["ctx_home_score"] = int(sel_row["home_score"])
    st.session_state["ctx_away_score"] = int(sel_row["away_score"])
    st.session_state["ctx_home_fouls"] = int(sel_row["home_team_fouls_qtr"])
    st.session_state["ctx_away_fouls"] = int(sel_row["away_team_fouls_qtr"])

    import json as _json
    home_pids_raw = [int(p) for p in _json.loads(sel_row["home_players"])]
    away_pids_raw = [int(p) for p in _json.loads(sel_row["away_players"])]
    home_slots    = assign_to_slots(home_pids_raw, pid_to_pos, pool_by_pos)
    away_slots    = assign_to_slots(away_pids_raw, pid_to_pos, pool_by_pos)

    for i in range(5):
        st.session_state[f"h_slot_{i}"] = home_slots[i]
        st.session_state[f"a_slot_{i}"] = away_slots[i]
        st.session_state[f"h_slot_{i}_widget"] = home_slots[i]
        st.session_state[f"a_slot_{i}_widget"] = away_slots[i]

# ── Sidebar: editable context ──────────────────────────────────────────────────

st.sidebar.divider()
st.sidebar.subheader("Game Context")

period = st.sidebar.radio("Period", [1, 2, 3, 4], horizontal=True, key="ctx_period")

c1, c2 = st.sidebar.columns(2)
clock_min = c1.number_input("Min", 0, 12, step=1, key="ctx_clock_min")
clock_sec = c2.number_input("Sec", 0, 59, step=1, key="ctx_clock_sec")

home_score = st.sidebar.number_input("Home Score", 0, 250, step=1, key="ctx_home_score")
away_score = st.sidebar.number_input("Away Score", 0, 250, step=1, key="ctx_away_score")

f1, f2 = st.sidebar.columns(2)
home_fouls = f1.number_input("Home Fouls", 0, 6, step=1, key="ctx_home_fouls")
away_fouls = f2.number_input("Away Fouls", 0, 6, step=1, key="ctx_away_fouls")

clock_secs = int(clock_min) * 60 + int(clock_sec)
ctx_vals = {
    "period":     int(period),
    "clock":      clock_secs,
    "home_score": int(home_score),
    "away_score": int(away_score),
    "home_fouls": int(home_fouls),
    "away_fouls": int(away_fouls),
}

# ── Position boxes ─────────────────────────────────────────────────────────────

def _player_label(pid):
    name = pid_to_name.get(pid, f"ID {pid}")
    pos  = pid_to_pos.get(pid, "?")
    in_cache = pid in bundle["cache"]
    return f"{name} ({pos})" + ("" if in_cache else " ⚠")


def _slot_selectbox(side_prefix: str, slot_idx: int, label: str, pool_pids: list):
    key = f"{side_prefix}_slot_{slot_idx}"
    current = st.session_state.get(key)

    # Build option list: preferred pool first, then all others
    other_pids = [p for p in all_pids if p not in pool_pids]
    options    = pool_pids + other_pids

    default_idx = options.index(current) if current in options else 0
    st.caption(label)
    return st.selectbox(
        f"##{key}",
        options=options,
        index=default_idx,
        format_func=_player_label,
        key=f"{key}_widget",
        label_visibility="collapsed",
    )


hdr_col, btn_col = st.columns([5, 1])
hdr_col.subheader(f"{home_team}  (Home)")
if btn_col.button("↺ Reset lineup", help="Restore real on-court lineup for this moment"):
    import json as _json
    _home_raw = [int(p) for p in _json.loads(sel_row["home_players"])]
    _away_raw = [int(p) for p in _json.loads(sel_row["away_players"])]
    _hs = assign_to_slots(_home_raw, pid_to_pos, pool_by_pos)
    _as = assign_to_slots(_away_raw, pid_to_pos, pool_by_pos)
    for _i in range(5):
        st.session_state[f"h_slot_{_i}_widget"] = _hs[_i]
        st.session_state[f"a_slot_{_i}_widget"] = _as[_i]
    st.rerun()
home_cols = st.columns(5)
home_pids_selected = []
for i, (label, pos) in enumerate(zip(SLOT_LABELS, SLOT_POS)):
    with home_cols[i]:
        pid = _slot_selectbox("h", i, label, pool_by_pos[pos])
        home_pids_selected.append(pid)

st.divider()

st.subheader(f"{away_team}  (Away)")
away_cols = st.columns(5)
away_pids_selected = []
for i, (label, pos) in enumerate(zip(SLOT_LABELS, SLOT_POS)):
    with away_cols[i]:
        pid = _slot_selectbox("a", i, label, pool_by_pos[pos])
        away_pids_selected.append(pid)

# ── Warn about players missing from feature cache ─────────────────────────────

missing = [
    pid_to_name.get(p, str(p))
    for p in home_pids_selected + away_pids_selected
    if p not in bundle["cache"]
]
if missing:
    st.warning(f"These players have no feature data and will use zeros: {', '.join(missing)}")

# ── Predict ────────────────────────────────────────────────────────────────────

if st.button("Predict", type="primary"):
    with st.spinner("Running inference..."):
        res = run_inference(bundle, home_pids_selected, away_pids_selected, ctx_vals)

    st.divider()

    # Ground truth: only show when selected lineup == real on-court lineup
    import json as _json
    real_home = set(int(p) for p in _json.loads(sel_row["home_players"]))
    real_away = set(int(p) for p in _json.loads(sel_row["away_players"]))
    lineup_is_real = (set(home_pids_selected) == real_home and
                      set(away_pids_selected) == real_away)

    gt_sdc = gt_lookup.get((game_id, int(sel_row["abs_seconds"])))
    gt_label = None
    if lineup_is_real and gt_sdc is not None:
        gt_label = 1 if gt_sdc > 0 else 0   # 1 = home won the window

    def _gt_suffix(is_home_perspective: bool) -> str:
        if gt_label is None:
            return ""
        # is_home_perspective=True → show home GT, False → show away GT
        gt_won = (gt_label == 1) if is_home_perspective else (gt_label == 0)
        return " (GT: ✓)" if gt_won else " (GT: ✗)"

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Home Win Probability" + _gt_suffix(True),  f"{res['home_win_prob']:.1%}")
    mc2.metric("Predicted Diff (8-min)" + (" (GT: " + (f"+{gt_sdc}" if gt_sdc and gt_sdc > 0 else str(gt_sdc)) + ")" if lineup_is_real and gt_sdc is not None else ""),
               f"{res['diff_pred']:+.2f} pts")
    mc3.metric("Sigmoid", f"{res['home_win_prob']:.4f}")

    st.divider()

    # Slot order (for transparency)
    sc1, sc2 = st.columns(2)
    with sc1:
        st.caption(f"{home_team} — model slot order (by plus_minus_avg20 ↓)")
        for i, pid in enumerate(res["home_sorted"]):
            pm = bundle["cache"].get(pid, {}).get("plus_minus_avg20", 0.0)
            st.write(f"Slot {i+1}: **{pid_to_name.get(pid, pid)}** &nbsp; ±{pm:.3f} pm/min")
    with sc2:
        st.caption(f"{away_team} — model slot order (by plus_minus_avg20 ↓)")
        for i, pid in enumerate(res["away_sorted"]):
            pm = bundle["cache"].get(pid, {}).get("plus_minus_avg20", 0.0)
            st.write(f"Slot {i+1}: **{pid_to_name.get(pid, pid)}** &nbsp; ±{pm:.3f} pm/min")

    st.divider()

    # Attention bars
    ac1, ac2 = st.columns(2)
    with ac1:
        st.subheader(f"{home_team} Attention")
        h_names = [f"S{i+1} {pid_to_name.get(p, p)}" for i, p in enumerate(res["home_sorted"])]
        st.bar_chart(pd.DataFrame({"weight": res["home_attn"]}, index=h_names))
    with ac2:
        st.subheader(f"{away_team} Attention")
        a_names = [f"S{i+1} {pid_to_name.get(p, p)}" for i, p in enumerate(res["away_sorted"])]
        st.bar_chart(pd.DataFrame({"weight": res["away_attn"]}, index=a_names))

    # Debug expanders
    with st.expander("Context — raw → scaled"):
        ctx_df = pd.DataFrame({
            "raw":      [res["raw_ctx"][k] for k in CONTEXT_NAMES],
            "÷ scale":  [CONTEXT_SCALE[k]  for k in CONTEXT_NAMES],
            "→ model":  res["ctx_scaled"],
        }, index=CONTEXT_NAMES)
        st.dataframe(
            ctx_df.style.format({"raw": "{:.4f}", "÷ scale": "{:.1f}", "→ model": "{:.6f}"}),
            use_container_width=True,
        )

    def _show_feature_matrix(pids_sorted, raw_mat, norm_mat, team_name):
        with st.expander(f"{team_name} — feature matrix (raw → model input)"):
            for i, pid in enumerate(pids_sorted):
                st.write(f"**Slot {i+1}: {pid_to_name.get(pid, pid)}**")
                fdf = pd.DataFrame({
                    "raw":        raw_mat[i],
                    "model_in":   norm_mat[i],
                    "rule":       [
                        f"/ {CONST_DIV[f]}" if f in CONST_DIV
                        else "z-score" if f in ZSCORE_FEATS
                        else "—"
                        for f in FEATURE_NAMES
                    ],
                }, index=FEATURE_NAMES)
                st.dataframe(
                    fdf.style.format({"raw": "{:.4f}", "model_in": "{:.6f}"}),
                    use_container_width=True,
                )

    _show_feature_matrix(res["home_sorted"], res["home_raw"], res["home_norm"], home_team)
    _show_feature_matrix(res["away_sorted"], res["away_raw"], res["away_norm"], away_team)
