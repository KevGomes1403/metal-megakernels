"""Architecture registry for the generic mkc benchmarks: name -> (default model dir, decoder class, language-model picker)."""


def arch(name):
    if name == "qwen3":
        from mkc.models.qwen3 import Qwen3Decoder
        return "models/mlx/Qwen3-0.6B-4bit", Qwen3Decoder, lambda m: m
    if name == "gptoss":
        from mkc.models.gptoss import GptOssDecoder
        return "models/mlx/gpt-oss-20b-MXFP4-Q4", GptOssDecoder, lambda m: m
    if name == "qwen35":
        from mkc.models.qwen35 import Qwen35Decoder
        return "models/mlx/Qwen3.5-35B-A3B-4bit", Qwen35Decoder, lambda m: m.language_model
    if name == "nemotron":
        from mkc.models.nemotron import NemotronDecoder
        return "models/mlx/Nemotron-3-Nano-30B-A3B-4bit", NemotronDecoder, lambda m: m
    if name == "glm":
        from mkc.models.glm import GlmDecoder
        return "models/mlx/GLM-4.7-Flash-4bit", GlmDecoder, lambda m: m
    raise SystemExit(f"unknown arch {name}")
