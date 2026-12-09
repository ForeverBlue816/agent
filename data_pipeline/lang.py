"""极简语言判别：只区分中文、英文和其他，按字符构成判断，不依赖外部库。"""
import re

CJK = re.compile(r"[一-鿿㐀-䶿]")
LATIN = re.compile(r"[A-Za-z]")
KANA_HANGUL = re.compile(r"[぀-ヿ가-힯]")


def detect_lang(text):
    if not text: return None
    cjk, lat, other = len(CJK.findall(text)), len(LATIN.findall(text)), len(KANA_HANGUL.findall(text))
    if cjk + lat + other < 3: return None
    if other > max(cjk, lat) * 0.3 and other >= 3: return "other"
    if cjk >= 0.3 * (cjk + lat / 4): return "zh"      # 一个汉字的信息量约等于四个拉丁字母
    return "en" if lat else "other"
