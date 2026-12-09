"""采集后的二次脱敏。

采集阶段已经把作者换成加盐哈希；这一步再处理三件事：
  1. 正文里的个人信息：@用户名、u/用户名、邮箱、手机号、身份证号、IP、微信/QQ 号、长数字串、链接；
  2. 帖子 id：换成加盐哈希，原始 id 的对照表只留在本地（id_map.parquet，不进仓库）；
  3. 丢掉 raw/ 原始文件和已删除帖子的残留正文。

只有脱敏后的目录可以送进大模型接口或用于实验；任何带原文的目录都不能提交到仓库。
"""
import hashlib
import re

URL = re.compile(r"(?:https?://|www\.)[^\s<>\]\)）】]+", re.I)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
REDDIT_USER = re.compile(r"(?<![A-Za-z0-9])/?u/[A-Za-z0-9_-]{3,}")
HANDLE = re.compile(r"(?<![A-Za-z0-9])@[\w一-鿿.-]{2,30}(?:@[\w.-]+)?")
CN_ID = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
CN_MOBILE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
INTL_PHONE = re.compile(r"(?<![\w+])\+\d[\d\s().-]{7,}\d")
IPV4 = re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")
CONTACT = re.compile(r"(?<![A-Za-z])(?:微信号?|wechat|weixin|vx|v信|qq)\s*[:：号是]?\s*[A-Za-z0-9_-]{5,20}", re.I)
FEDI = re.compile(r"(?<![A-Za-z0-9])@[\w.-]+@[\w-]+(?:\.[\w-]+)+")
LONG_NUM = re.compile(r"(?<!\d)\d{9,}(?!\d)")

# 顺序有讲究：先处理链接和邮箱，免得里面的 @ 和数字被后面的规则拆散
RULES = [
    ("url", URL, None), ("user", FEDI, "[USER]"), ("email", EMAIL, "[EMAIL]"), ("contact", CONTACT, "[CONTACT]"),
    ("user", REDDIT_USER, "[USER]"), ("user", HANDLE, "[USER]"),
    ("id_number", CN_ID, "[ID]"), ("phone", CN_MOBILE, "[PHONE]"), ("phone", INTL_PHONE, "[PHONE]"),
    ("ip", IPV4, "[IP]"), ("long_number", LONG_NUM, "[NUM]"),
]
REMOVED = {"[removed]", "[deleted]", "[ removed by reddit ]"}


def _url_token(m):
    host = re.sub(r"^(?:https?://)?(?:www\.)?", "", m.group(0), flags=re.I).split("/")[0].split("?")[0].lower()
    host = re.sub(r"[^a-z0-9.-]", "", host)
    return f"[URL:{host}]" if host else "[URL]"


def scrub(text):
    """返回 (脱敏后的文本, {规则名: 替换次数})。"""
    counts = {}
    if not text: return "", counts
    if text.strip().lower() in REMOVED: return "", {"removed_placeholder": 1}
    for name, pat, token in RULES:
        text, n = pat.subn(_url_token if token is None else token, text)
        if n: counts[name] = counts.get(name, 0) + n
    return text, counts


def residual_pii(text):
    """脱敏后的文本里还剩多少条疑似个人信息（应为 0）。"""
    if not text: return 0
    t = re.sub(r"\[URL:[^\]]*\]", "", text)
    return sum(len(pat.findall(t)) for _, pat, _ in RULES)


def hash_id(value, salt):
    if value is None or (isinstance(value, float) and value != value): return None
    return hashlib.sha256(f"{salt}:id:{value}".encode("utf-8")).hexdigest()[:16]


def deidentify_frame(df, salt):
    """返回 (脱敏后的 DataFrame, id 对照表, 替换统计)。输入不会被修改。"""
    import pandas as pd
    out = df.copy()
    totals = {}
    texts = []
    for t in out["text"].fillna(""):
        s, c = scrub(t); texts.append(s)
        for k, v in c.items(): totals[k] = totals.get(k, 0) + v
    out["text"] = texts
    id_map = pd.DataFrame({"post_id_original": df["post_id"], "post_id": [hash_id(v, salt) for v in df["post_id"]]})
    for col in ("post_id", "thread_id", "parent_id"):
        out[col] = [hash_id(v, salt) for v in df[col]]
    return out, id_map, totals
