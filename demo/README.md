# Extension demo

`sales_report.py` has 10 outdated calls (pandas, numpy, scikit-learn, torch) that the ONNX CodeBERT
detector flags (scores 0.999-1.0). Fixer results on these 10 lines:

| fixer model (`outdatedChecker.fixerModel`) | fixed correctly | time per fix |
|---|---|---|
| `qwen2.5-coder:3b` (Ollama) | 10/10 | ~5 s |
| `hf.co/jfrancoboeta/Llama-distilled-Qwen2.5-Coder-1.5B-DPO-current-api-GGUF` (Ollama) | 6/10 | ~4 s |
| empty = backend default (DPO 1.5B via transformers) | ~same as the GGUF, reloads per fix | ~35 s |

1. `uv sync --extra onnx --extra ml`, `ollama pull qwen2.5-coder:3b`.
2. VS Code settings: `"outdatedChecker.fixerModel": "qwen2.5-coder:3b"`.
3. Open this folder, trust the workspace, open `sales_report.py`, run
   **Outdated Checker: Check Current File** (Ctrl+Shift+P), then Ctrl+. on a squiggle -> **Fix with Qwen**.

To install the extension without F5, link it into VS Code's extensions folder (Windows):
`mklink /J %USERPROFILE%\.vscode\extensions\cs6120-project.outdated-ai-code-checker-0.2.0 <repo>\vscode-extension`
then reload the window.
