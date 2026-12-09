"""列出某个服务商当前可用的模型 ID，用来确认模型名。

  python scripts/list_models.py                      # DeepSeek
  python scripts/list_models.py --provider openai
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from osa.env import load_env_file
from osa.providers import PROVIDERS
from openai import OpenAI

load_env_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
ap = argparse.ArgumentParser(description="列出模型 ID")
ap.add_argument("--provider", choices=sorted(PROVIDERS), default="deepseek")
ap.add_argument("--base-url", default=None)
a = ap.parse_args()
url, env, _ = PROVIDERS[a.provider]
api_key = os.environ.get(env)
if not api_key:
    sys.exit(f"没有找到环境变量 {env}")
client = OpenAI(api_key=api_key, base_url=a.base_url or os.environ.get("DEEPSEEK_BASE_URL" if a.provider == "deepseek" else "", url))
for m in sorted(client.models.list(), key=lambda x: x.id):
    print(m.id)
