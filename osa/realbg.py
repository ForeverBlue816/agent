"""真实背景上的半合成回合。

背景流来自抓取并脱敏后的真实数据：真实的发帖时间、真实的用户活跃分布、真实的立场序列（分类器标注）、
真实的新闻标题和高赞帖片段。在这条真实背景上按沙盒同样的五类情景注入效应，于是每个回合仍有确定的真值。

三点必须清楚：
  * 注入的是数值层面的效应（立场偏移、新增账号、标注漂移）；触发源的文字是真实的，时间是人为安排的。
  * 真值只在背景本身没有真实转折时才可靠。用 null_check() 检查；有真实转折的时间窗应当留作"真实事件"评测，
    不应当用作注入背景。
  * 在人工金标到位之前，审计检验用的"金标"是分类器标注加上一个占位的标注噪声（label_noise_sd）。
    拿到人工标注后，用实测的人机分歧替换它。
"""
from dataclasses import dataclass
import json, re
from pathlib import Path

import numpy as np

from .sandbox import Episode, TYPES, SPURIOUS_SUBTYPES

_norm = lambda s: re.sub(r"[^0-9a-z一-鿿]+", " ", (s or "").lower()).strip()


@dataclass
class Background:
    name: str
    T: int
    t: np.ndarray
    user: np.ndarray
    stance: np.ndarray
    cluster: np.ndarray
    age: np.ndarray
    first_seen: np.ndarray
    news_on: list
    news_off: list
    viral: list
    entity: str
    has_age: bool


def load_background(event_dir, stance_path=None):
    import pandas as pd, yaml
    d = Path(event_dir)
    event = yaml.safe_load((d / "event.yaml").read_text(encoding="utf-8"))
    df = pd.read_parquet(d / "posts.parquet")
    sp = Path(stance_path) if stance_path else d / "stance.parquet"
    if not sp.exists(): raise FileNotFoundError(f"没有立场标注 {sp}；先运行 scripts/label_stance.py")
    df = df.merge(pd.read_parquet(sp)[["post_id", "stance"]], on="post_id", how="inner")
    df = df[df.on_topic.astype(bool) & df.stance.notna()].copy()
    ts = lambda v: pd.Timestamp(v).timestamp() if pd.Timestamp(v).tzinfo else pd.Timestamp(v, tz="UTC").timestamp()
    ws, we = ts(event["window_start_utc"]), ts(event["window_end_utc"])
    codes, _ = pd.factorize(df.author_hash)                    # 空作者得到 -1：各算一个只出现一次的用户
    nxt = codes.max() + 1 if len(codes) else 0
    codes = codes.copy(); miss = codes < 0
    codes[miss] = nxt + np.arange(miss.sum())
    df["u"] = codes
    first = df.groupby("u").created_utc.min()
    first_seen = np.full(int(codes.max()) + 1, np.inf); first_seen[first.index.values] = (first.values - ws) / 3600
    key = df.text.fillna("").map(_norm)
    key = key.where(key.str.len() >= 30)
    vc = key.value_counts(); dup = set(vc[vc >= 2].index)
    cl, _ = pd.factorize(key.where(key.isin(dup)))
    df["cluster"] = cl
    age = (df.created_utc - df.author_created_utc) / 86400 if df.author_created_utc.notna().any() else np.nan
    df["age"] = age
    w = df[(df.created_utc >= ws) & (df.created_utc < we)].sort_values("created_utc")
    def bank(rows):
        seen, out = set(), []
        for s in rows:
            k = _norm(s)
            if len(k) >= 15 and k not in seen: seen.add(k); out.append(" ".join(str(s).split())[:140])
        return out
    news = [json.loads(l) for l in open(d / "news.jsonl", encoding="utf-8") if l.strip()] if (d / "news.jsonl").exists() else []
    top = w[w.parent_id.isna()].sort_values("score", ascending=False).head(40)
    return Background(name=d.name, T=int((we - ws) // 3600), t=((w.created_utc.values - ws) / 3600).astype(float),
                      user=w.u.values.astype(int), stance=np.clip(w.stance.values.astype(float), -1, 1),
                      cluster=w.cluster.values.astype(int), age=np.asarray(w.age.values, float),
                      first_seen=first_seen, news_on=bank(n["title"] for n in news if n.get("on_topic")),
                      news_off=bank(n["title"] for n in news if not n.get("on_topic")),
                      viral=bank(top.text.fillna("")), entity=str(event.get("topic_entity")),
                      has_age=bool(np.isfinite(np.asarray(w.age.values, float)).any()))


def null_check(bg, bin_h=3, zthr=4.0):
    """背景本身有没有变点。返回 (是否可当作无转折背景, 候选变点列表)。"""
    from .tools import ToolEnv
    ep = Episode(0, "null", "", bg.T, {"entity": bg.entity, "keyword": bg.entity.lower()},
                 dict(t=bg.t, user=bg.user, true=bg.stance, clf=bg.stance, cluster=bg.cluster, age=bg.age),
                 bg.first_seen, [], {})
    c = ToolEnv(ep, bin_h=bin_h).stat_falsify("scan_cp", 0, bg.T)["cp_candidates"]
    return len(c) == 0, c


def _jaccard(a, b):
    A, B = set(_norm(a).split()), set(_norm(b).split())
    return len(A & B) / max(1, len(A | B))


def make_real_episode(bg, seed, etype, subtype="", T=240, label_noise_sd=0.30):
    rng = np.random.default_rng(seed)
    T = min(T, bg.T)
    off = 24 * int(rng.integers(0, (bg.T - T) // 24 + 1))
    m = (bg.t >= off) & (bg.t < off + T)
    t, user, base = bg.t[m] - off, bg.user[m].copy(), bg.stance[m].copy()
    cluster, age = bg.cluster[m].copy(), bg.age[m].copy()
    U = len(bg.first_seen)
    first_seen = bg.first_seen - off
    hr = np.minimum(t.astype(int), T - 1)
    vol = np.bincount(hr, minlength=T).astype(float)
    sm = np.convolve(vol, np.ones(3) / 3, mode="same")
    sign = rng.choice([-1.0, 1.0])
    meta = {"background": bg.name, "offset_h": off}
    cand = np.arange(72, min(168, T - 60))
    if etype == "spurious" and subtype == "night_outliers":
        t0 = float(cand[np.argmin(sm[cand])])
    else:
        busy = cand[sm[cand] >= np.median(sm[cand])]
        t0 = float(rng.choice(busy))
    bias = np.zeros(T)
    if etype == "spurious" and subtype == "clf_drift":
        db = sign * rng.uniform(0.12, 0.20); bias[int(t0):] = db; meta["bias_shift"] = db
    if etype == "spurious" and subtype == "volume_burst":
        idx = np.flatnonzero((t >= t0) & (t < t0 + 24))
        if len(idx):
            pick = rng.choice(idx, 2 * len(idx))
            t = np.concatenate([t, t0 + rng.random(len(pick)) * 24]); user = np.concatenate([user, user[pick]])
            base = np.concatenate([base, np.clip(base[pick] + rng.normal(0, 0.1, len(pick)), -1, 1)])
            cluster = np.concatenate([cluster, np.full(len(pick), -1)]); age = np.concatenate([age, age[pick]])
    if etype in ("external_shock", "endogenous_viral", "confounded"):
        delta = sign * rng.uniform(0.24, 0.42); q = rng.uniform(0.8, 1.0)
        resp = rng.random(U) < q; onset = t0 + rng.exponential(2.0, U)
        base = np.clip(base + np.where(resp[user] & (t >= onset[user]), delta, 0.0), -1, 1)
        meta.update(delta=delta, responder_frac=q)
    if etype == "spurious" and subtype == "night_outliers":
        k = int(rng.integers(9, 16)); who = rng.choice(np.unique(user), size=4, replace=False)
        t = np.concatenate([t, t0 + rng.random(k) * 3]); user = np.concatenate([user, rng.choice(who, k)])
        base = np.concatenate([base, np.full(k, sign)]); cluster = np.concatenate([cluster, np.full(k, -1)])
        age = np.concatenate([age, np.full(k, np.nan) if not bg.has_age else rng.exponential(900, k) + 14])
    if etype == "cib_astroturf":
        strong = subtype != "weak"
        dup_p, young_p = (0.7, 0.9) if strong else (0.25, 0.4)
        rho = rng.uniform(0.35, 0.8); dur = int(rng.integers(40, 72)); nb = int(rng.integers(40, 120))
        hrs = np.arange(int(t0), min(T, int(t0) + dur))
        nb_t = rng.poisson(rho * np.maximum(sm[hrs], 1.0)); K = int(nb_t.sum())
        bu = U + rng.integers(0, nb, K)
        bage_u = np.where(rng.random(nb) < young_p, rng.uniform(0, 10, nb), rng.exponential(900, nb) + 14)
        t = np.concatenate([t, np.repeat(hrs, nb_t) + rng.random(K)]); user = np.concatenate([user, bu])
        base = np.concatenate([base, sign * rng.uniform(0.8, 1.0, K)])
        cluster = np.concatenate([cluster, np.where(rng.random(K) < dup_p, 10**6 + rng.integers(0, 5, K), -1)])
        age = np.concatenate([age, bage_u[bu - U] if bg.has_age else np.full(K, np.nan)])
        meta.update(bot_ratio=rho, duration_h=dur, n_bots=nb, strong=strong)
    order = np.argsort(t)
    t, user, base, cluster, age = t[order], user[order], base[order], cluster[order], age[order]
    hr = np.minimum(t.astype(int), T - 1)
    clf = np.clip(base + bias[hr], -1, 1)
    gold = np.clip(base - rng.normal(0, label_noise_sd, len(t)), -1, 1)      # 占位金标：见模块说明
    n_users = int(user.max()) + 1
    fs = np.full(n_users, np.inf); fs[: len(first_seen)] = first_seen[:n_users] if len(first_seen) >= n_users else first_seen
    np.minimum.at(fs, user, t)

    # ---- 新闻与高赞帖：真实文字，时间按情景安排 ----
    pool_on = list(rng.permutation(bg.news_on)); pool_off = list(rng.permutation(bg.news_off)); pool_p = list(rng.permutation(bg.viral))
    if len(pool_on) < 5 or len(pool_off) < 6 or len(pool_p) < 4:
        raise ValueError(f"{bg.name}：新闻或高赞帖太少，无法构造回合")
    items = []
    def add(kind, when, text, on_topic):
        items.append(dict(kind=kind, t=round(float(when), 2), text=text, on_topic=on_topic)); return items[-1]
    def far():
        while True:
            x = rng.uniform(6, T - 6)
            if abs(x - t0) >= 24: return x
    trig = []
    if etype == "external_shock": trig.append(add("news", t0, pool_on.pop(), True))
    elif etype == "endogenous_viral": trig.append(add("post", t0, pool_p.pop(), True))
    elif etype == "confounded":
        first = pool_on.pop(); trig.append(add("news", t0 - rng.uniform(0.5, 3.0), first, True))
        if rng.random() < 0.5:
            second = next((x for x in pool_on if _jaccard(x, first) < 0.3), None)   # 避免同一报道的两种写法
            if second is None: trig.append(add("post", t0, pool_p.pop(), True))
            else: pool_on.remove(second); trig.append(add("news", t0, second, True))
        else: trig.append(add("post", t0, pool_p.pop(), True))
    elif etype == "cib_astroturf" and rng.random() < 0.3: add("news", t0 - rng.uniform(0, 2), pool_on.pop(), True)
    elif etype == "spurious" and subtype == "volume_burst": add("news", t0, pool_on.pop(), True)
    elif etype == "spurious" and subtype == "clf_drift": add("post", t0, pool_p.pop(), True)
    for _ in range(int(rng.integers(1, 3))): add("news", far(), pool_on.pop(), True)
    for _ in range(int(rng.integers(1, 3))): add("post", far(), pool_p.pop(), True)
    for _ in range(int(rng.integers(3, 6))): add("news", far(), pool_off.pop(), False)
    if etype in ("external_shock", "endogenous_viral") and rng.random() < 0.3:
        add("news", t0 + rng.uniform(-3, 1), pool_off.pop(), False); meta["near_miss_off_topic"] = True
    items.sort(key=lambda d: d["t"])
    perm = rng.permutation(900) + 100; nn = pp = 0
    for d in items:
        if d["kind"] == "news": d["id"] = f"N{perm[nn]}"; nn += 1
        else: d["id"] = f"P{perm[300 + pp]}"; pp += 1
    verdict = {"external_shock": "Shift", "endogenous_viral": "Shift", "cib_astroturf": "Manipulated_Shift",
               "spurious": "No_Shift", "confounded": "Abstain_Confounded"}[etype]
    mech = {"external_shock": "External_Shock", "endogenous_viral": "Endogenous_Persuasion",
            "cib_astroturf": "CIB_Astroturfing"}.get(etype, "None")
    truth = dict(verdict=verdict, t0=t0, trigger_ids=[d["id"] for d in trig], mechanism=mech)
    posts = dict(t=t, user=user, true=gold, clf=clf, cluster=cluster, age=age)
    return Episode(seed, etype, subtype, T, {"entity": bg.entity, "keyword": bg.entity.lower()}, posts, fs, items, truth, meta)


def make_real_suite(backgrounds, n_per_type=20, seed0=5000):
    eps, seed = [], seed0
    for i in range(n_per_type):
        for et in TYPES:
            sub = ""
            if et == "spurious": sub = SPURIOUS_SUBTYPES[i % 3]
            if et == "cib_astroturf": sub = "strong" if i % 2 == 0 else "weak"
            eps.append(make_real_episode(backgrounds[seed % len(backgrounds)], seed, et, sub)); seed += 1
    return eps
