"""对一个采集好的事件目录做二次脱敏，输出一个可以用于实验的新目录。

  python scripts/deidentify_event.py --event-dir data/<事件> --out data/<事件>_deid

输出目录里只有：event.yaml、posts.parquet（正文已脱敏、id 已哈希、已标注语言）、news.jsonl、
deidentify_report.json。原始 id 的对照表写到 <原目录>/id_map.parquet，只留在本地。
"""
import argparse, json, shutil, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline.deidentify import deidentify_frame, residual_pii
from data_pipeline.hashing import get_salt
from data_pipeline.lang import detect_lang


def main():
    ap = argparse.ArgumentParser(description="事件目录二次脱敏")
    ap.add_argument("--event-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--salt-root", default="data", help="盐文件所在目录（与采集时相同）")
    a = ap.parse_args()
    src, out = Path(a.event_dir), Path(a.out)
    if out.resolve() == src.resolve(): sys.exit("--out 不能与 --event-dir 相同")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(src / "posts.parquet")
    clean, id_map, totals = deidentify_frame(df, get_salt(a.salt_root))
    if not clean["lang"].notna().any(): clean["lang"] = clean["text"].map(detect_lang)
    clean.to_parquet(out / "posts.parquet", index=False)
    id_map.to_parquet(src / "id_map.parquet", index=False)
    for name in ("event.yaml", "news.jsonl"):
        if (src / name).exists(): shutil.copy(src / name, out / name)
    report = {"rows": int(len(clean)), "replacements": totals,
              "rows_with_residual_pii": int(clean.text.map(residual_pii).gt(0).sum()),
              "lang": clean.lang.value_counts(dropna=False).rename(index=lambda x: "unknown" if x != x or x is None else x).to_dict()}
    json.dump(report, open(out / "deidentify_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n脱敏目录：{out}\n原始 id 对照表（不要提交）：{src / 'id_map.parquet'}")


if __name__ == "__main__":
    main()
