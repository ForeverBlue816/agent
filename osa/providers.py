"""服务商预设：名字 -> (接口地址, 存放 key 的环境变量, 是否发送 DeepSeek 风格的 thinking 参数)。

除 deepseek 外都没有对着真实接口测过。模型名不在这里写死：用
  python scripts/list_models.py --provider <名字>
查当前可用的模型，再用 --model 传给 run_agent.py。
"""
PROVIDERS = {
    "deepseek":   ("https://api.deepseek.com", "DEEPSEEK_API_KEY", True),
    "openai":     ("https://api.openai.com/v1", "OPENAI_API_KEY", False),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", False),
    "anthropic":  ("https://api.anthropic.com/v1/", "ANTHROPIC_API_KEY", False),
    "qwen":       ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY", False),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", False),
    "vllm":       ("http://localhost:8000/v1", "VLLM_KEY", False),
}
