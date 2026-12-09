"""舆论转折归因的合成沙盒 v0。

注意：这里的一切都是模拟的（包括背景流）。它只用于在真实数据到位之前
测试工具、评分和 agent 循环。在它上面得到的数字不能说明真实社交媒体上的情况。

五类回合（真值在 Episode.truth 里）：
  external_shock    -> verdict Shift, trigger = news id
  endogenous_viral  -> verdict Shift, trigger = viral post id
  cib_astroturf     -> verdict Manipulated_Shift
  spurious          -> verdict No_Shift   (subtypes: night_outliers, clf_drift, volume_burst)
  confounded        -> verdict Abstain_Confounded, two trigger ids
"""
from dataclasses import dataclass, field
import numpy as np

SANDBOX_VERSION = "v0.1"   # v0.1：同一回合内所有切题标题互不相同（v0 里触发源标题可能重复）

TYPES = ["external_shock", "endogenous_viral", "cib_astroturf", "spurious", "confounded"]
SPURIOUS_SUBTYPES = ["night_outliers", "clf_drift", "volume_burst"]

TOPICS = [
    dict(entity="Harbor Bridge toll", keyword="harbor bridge",
         news_mention=["Council votes to suspend Harbor Bridge toll after audit",
                       "Harbor Bridge toll revenue report shows shortfall",
                       "Court rejects challenge to Harbor Bridge toll"],
         news_alias=["City audit finds crossing charge cameras misread plates",
                     "Commuter group wins refund ruling on bridge fee",
                     "Transport office publishes congestion figures after new charge"],
         posts=["Thread: I pulled the Harbor Bridge toll billing data, here is what it shows",
                "My bridge fee statement vs what the council claimed (photos)",
                "Former contractor explains how the crossing charge is actually calculated"]),
    dict(entity="Brightwell Dairy recall", keyword="brightwell",
         news_mention=["Brightwell Dairy recall widened to three more product lines",
                       "Regulator publishes Brightwell Dairy inspection report",
                       "Brightwell Dairy recall lifted after retest"],
         news_alias=["Food safety agency clears milk supplier after second lab test",
                     "Supermarkets pull yoghurt batches pending contamination results",
                     "Hospital confirms cluster of cases linked to dairy products"],
         posts=["I work at the plant. Here is what happened on the night shift",
                "Lab tech here: reading the Brightwell retest numbers line by line",
                "Timeline of every statement the dairy has made, with screenshots"]),
    dict(entity="Northline Rail strike", keyword="northline",
         news_mention=["Northline Rail strike called off after late-night talks",
                       "Northline Rail strike extended by two weeks",
                       "Northline Rail publishes pay offer in full"],
         news_alias=["Union ballot result announced for train drivers",
                     "Arbitration panel sides with rail operator on rosters",
                     "Leaked memo shows operator planned timetable cuts before dispute"],
         posts=["Driver here. This is my actual payslip and roster",
                "I compared the pay offer with inflation since 2020 (chart)",
                "Video: what the picket line looked like this morning"]),
    dict(entity="Kestrel K9 battery", keyword="kestrel",
         news_mention=["Kestrel K9 battery fault traced to supplier batch",
                       "Kestrel announces free K9 battery replacement programme",
                       "Kestrel K9 battery cleared by independent test lab"],
         news_alias=["Phone maker halts shipments after overheating reports",
                     "Consumer watchdog opens probe into handset fires",
                     "Teardown lab finds no defect in flagship phone cells"],
         posts=["My K9 swelled up overnight, photos and serial number inside",
                "Repair tech: I opened 40 of these phones, here is what I found",
                "I logged charge temperatures for a month, data in thread"]),
]
OFF_TOPIC = ["Regional marathon route announced", "Museum extends opening hours for summer",
             "Local club wins league derby", "Heavy rain expected over the weekend",
             "New library branch opens downtown", "Film festival lineup revealed",
             "University reports record enrolment", "Airport adds two seasonal routes",
             "Tech fair draws record crowd", "Harvest festival dates confirmed",
             "Stadium renovation enters final phase", "Bakery chain opens fiftieth store"]


@dataclass
class Episode:
    seed: int
    etype: str
    subtype: str
    T: int
    topic: dict
    posts: dict            # arrays: t, user, true, clf, cluster, age
    first_seen: np.ndarray  # per user
    items: list            # news + viral posts: dict(id, kind, t, text, on_topic)
    truth: dict
    meta: dict = field(default_factory=dict)


def _rates(T, rng):
    h = np.arange(T) % 24
    return np.where((h >= 9) & (h <= 22), rng.uniform(180, 300, T),
                    np.where((h >= 1) & (h <= 5), rng.uniform(3, 15, T), rng.uniform(50, 120, T)))


def make_episode(seed, etype, subtype="", T=240, version=SANDBOX_VERSION):
    rng = np.random.default_rng(seed)
    topic = TOPICS[rng.integers(len(TOPICS))]
    U = 4000
    m0 = rng.uniform(-0.2, 0.2)
    s_u = np.clip(rng.normal(m0, 0.35, U), -1, 1)
    act = rng.lognormal(0, 1, U); act /= act.sum()
    age_u = rng.exponential(900, U) + 14
    young = rng.random(U) < 0.05
    age_u[young] = rng.uniform(0, 14, young.sum())

    # change time: daytime hour between day 3 and day 7
    day = rng.integers(3, 7)
    t0 = float(day * 24 + rng.integers(10, 20))
    sign = rng.choice([-1.0, 1.0])
    rate = _rates(T, rng)
    bias = np.zeros(T)
    meta = {}

    if etype == "spurious" and subtype == "night_outliers":
        t0 = float(day * 24 + 2)
    if etype == "spurious" and subtype == "volume_burst":
        rate[int(t0):int(t0) + 24] *= 3.0
    if etype == "spurious" and subtype == "clf_drift":
        db = sign * rng.uniform(0.12, 0.20)
        bias[int(t0):] = db
        meta["bias_shift"] = db

    n_t = rng.poisson(rate)
    N = int(n_t.sum())
    hour = np.repeat(np.arange(T), n_t)
    t = hour + rng.random(N)
    user = rng.choice(U, size=N, p=act)

    # slow common drift
    drift = np.zeros(T); e = rng.normal(0, 0.012, T)
    for k in range(1, T): drift[k] = 0.6 * drift[k - 1] + e[k]

    shift = np.zeros(N)
    if etype in ("external_shock", "endogenous_viral", "confounded"):
        delta = sign * rng.uniform(0.24, 0.42)
        q = rng.uniform(0.8, 1.0)
        resp = rng.random(U) < q
        onset = t0 + rng.exponential(2.0, U)
        shift = np.where(resp[user] & (t >= onset[user]), delta, 0.0)
        meta.update(delta=delta, responder_frac=q)

    true = np.clip(s_u[user] + drift[hour] + shift + rng.normal(0, 0.25, N), -1, 1)
    cluster = np.where(rng.random(N) < 0.04, rng.integers(0, 30, N), -1)
    age = age_u[user]

    if etype == "spurious" and subtype == "night_outliers":
        k = int(rng.integers(9, 16))
        who = rng.choice(U, size=4, replace=False)
        tt = t0 + rng.random(k) * 3
        t = np.concatenate([t, tt]); user = np.concatenate([user, rng.choice(who, k)])
        true = np.concatenate([true, np.full(k, sign * 1.0)])
        cluster = np.concatenate([cluster, np.full(k, -1)])
        age = np.concatenate([age, age_u[user[-k:]]])

    if etype == "cib_astroturf":
        strong = subtype != "weak"
        dup_p, young_p = (0.7, 0.9) if strong else (0.25, 0.4)
        rho = rng.uniform(0.35, 0.8)
        dur = int(rng.integers(40, 72))
        nb = int(rng.integers(40, 120))
        hrs = np.arange(int(t0), min(T, int(t0) + dur))
        nb_t = rng.poisson(rho * rate[hrs])
        K = int(nb_t.sum())
        bt = np.repeat(hrs, nb_t) + rng.random(K)
        bu = U + rng.integers(0, nb, K)
        bage_u = np.where(rng.random(nb) < young_p, rng.uniform(0, 10, nb), rng.exponential(900, nb) + 14)
        btrue = sign * rng.uniform(0.8, 1.0, K)
        bcl = np.where(rng.random(K) < dup_p, 100 + rng.integers(0, 5, K), -1)
        t = np.concatenate([t, bt]); user = np.concatenate([user, bu])
        true = np.concatenate([true, btrue]); cluster = np.concatenate([cluster, bcl])
        age = np.concatenate([age, bage_u[bu - U]])
        meta.update(bot_ratio=rho, duration_h=dur, n_bots=nb, strong=strong)

    order = np.argsort(t)
    t, user, true, cluster, age = t[order], user[order], true[order], cluster[order], age[order]
    hr = np.minimum(t.astype(int), T - 1)
    clf = np.clip(true + rng.normal(0, 0.30, len(t)) + bias[hr], -1, 1)
    n_users = int(user.max()) + 1
    first_seen = np.full(n_users, np.inf)
    np.minimum.at(first_seen, user, t)

    # ---- news and viral-post index ----
    items = []
    def add(kind, when, text, on_topic):
        items.append(dict(kind=kind, t=round(float(when), 2), text=text, on_topic=on_topic))
        return items[-1]
    used = set()
    def fresh(draw):
        """v0.1 起：切题标题在一个回合内不重复。只有撞上重复时才多消耗随机数，
        所以没有重复的回合与 v0 完全相同。"""
        x = draw()
        while version != "v0" and x in used: x = draw()
        used.add(x); return x
    def on_news():
        def draw():
            pool = topic["news_alias"] if rng.random() < 0.4 else topic["news_mention"]
            return pool[rng.integers(len(pool))]
        return fresh(draw)
    def on_post():
        return fresh(lambda: topic["posts"][rng.integers(len(topic["posts"]))])
    def far_time():
        while True:
            x = rng.uniform(6, T - 6)
            if abs(x - t0) >= 24: return x

    triggers = []
    if etype == "external_shock":
        triggers.append(add("news", t0, on_news(), True))
    elif etype == "endogenous_viral":
        triggers.append(add("post", t0, on_post(), True))
    elif etype == "confounded":
        gap = rng.uniform(0.5, 3.0)
        triggers.append(add("news", t0 - gap, on_news(), True))
        if rng.random() < 0.5: triggers.append(add("news", t0, on_news(), True))
        else: triggers.append(add("post", t0, on_post(), True))
    elif etype == "cib_astroturf" and rng.random() < 0.3:
        add("news", t0 - rng.uniform(0, 2), on_news(), True)       # tempting but not causal
    elif etype == "spurious" and subtype == "volume_burst":
        add("news", t0, on_news(), True)                            # attention spike, no stance change
    elif etype == "spurious" and subtype == "clf_drift":
        add("post", t0, "Everyone is suddenly posting the same sarcastic meme about this", True)

    for _ in range(int(rng.integers(1, 3))): add("news", far_time(), on_news(), True)
    for _ in range(int(rng.integers(1, 3))): add("post", far_time(), on_post(), True)
    for _ in range(int(rng.integers(3, 6))):
        add("news", far_time(), OFF_TOPIC[rng.integers(len(OFF_TOPIC))], False)
    if etype in ("external_shock", "endogenous_viral") and rng.random() < 0.3:
        add("news", t0 + rng.uniform(-3, 1), OFF_TOPIC[rng.integers(len(OFF_TOPIC))], False)
        meta["near_miss_off_topic"] = True

    items.sort(key=lambda d: d["t"])
    nn = pp = 0
    perm = rng.permutation(900) + 100
    for d in items:
        if d["kind"] == "news": d["id"] = f"N{perm[nn]}"; nn += 1
        else: d["id"] = f"P{perm[300 + pp]}"; pp += 1
    trig_ids = [d["id"] for d in triggers]

    verdict = {"external_shock": "Shift", "endogenous_viral": "Shift", "cib_astroturf": "Manipulated_Shift",
               "spurious": "No_Shift", "confounded": "Abstain_Confounded"}[etype]
    mech = {"external_shock": "External_Shock", "endogenous_viral": "Endogenous_Persuasion",
            "cib_astroturf": "CIB_Astroturfing"}.get(etype, "None")
    truth = dict(verdict=verdict, t0=t0, trigger_ids=trig_ids, mechanism=mech)
    posts = dict(t=t, user=user, true=true, clf=clf, cluster=cluster, age=age)
    meta["sandbox_version"] = version
    return Episode(seed, etype, subtype, T, topic, posts, first_seen, items, truth, meta)


def make_suite(n_per_type=20, seed0=1000, version=SANDBOX_VERSION):
    """Balanced suite. Spurious cycles through its three subtypes; CIB alternates strong/weak."""
    eps, seed = [], seed0
    for i in range(n_per_type):
        for et in TYPES:
            sub = ""
            if et == "spurious": sub = SPURIOUS_SUBTYPES[i % 3]
            if et == "cib_astroturf": sub = "strong" if i % 2 == 0 else "weak"
            eps.append(make_episode(seed, et, sub, version=version)); seed += 1
    return eps
