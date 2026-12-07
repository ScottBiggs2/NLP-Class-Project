# Outdated AI Code Checker — VS Code extension

CS 6120 project extension. Detects outdated Python APIs on open/save, displays diagnostics, and offers a Qwen Quick Fix with a diff preview and confirmation. It does not execute checked source.

## Setup

1. Merge the `codebert-onnx` and `qwen-fixer` backend branches into the same repository (coordinate with teammates). Keep this `vscode-extension` directory at the repository root. Do not replace teammates' backend files with this package.
2. From the root, install dependencies and export the trained model if not already exported:
   ```sh
   uv sync --extra ml --extra onnx
   uv run --extra ml --extra onnx python -m outdated_checker.detector.onnx_export
   uv run --extra ml --extra onnx python -m outdated_checker.detector.onnx_bench
   ```
   The detector expects `outputs/codebert-onnx/model.int8.onnx`, `tokenizer.json`, and `detector.json`. For runtime only, use `uv sync --extra onnx` if the resolved environment includes numpy and tokenizers; otherwise install the missing runtime dependencies or keep the ML extra installed. The ONNX detector does not import torch. Check the trained model is available before exporting. Run `uv lock` if dependencies change during merging.
3. Install Ollama, start its service and run `ollama pull qwen2.5-coder:3b` once.
4. Open `vscode-extension` in VS Code and press F5. Trust the project when prompted. Open a Python file in the development host and save it. Use Problems or Ctrl+. (Cmd+. on macOS), then choose **Fix with Qwen**.
5. Review the diff and notes, then select Apply Fix or Cancel. Changes remain unsaved until you save the document. If the source changes while Qwen runs, the proposed fix is discarded.

## Settings and integration

- `outdatedChecker.pythonPath`: defaults to the repository `.venv`, then system Python.
- `outdatedChecker.detectorFactory`: defaults to `outdated_checker.detector.onnx_detector:default_detector`. Set to an empty string explicitly to test the rule baseline. Only configure trusted factories.
- The checker uses a persistent Python subprocess with newline-delimited JSON. Each detector is loaded once and reused across saves. The process restarts on configuration changes or failures that terminate it; it is killed when the extension deactivates. The original one-shot JSON interface remains available.
- The fixer calls `python -m outdated_checker.fixer.bridge` from the repository root with `code` and the original `finding` on stdin. The bridge returns `fixed_code`, `changed`, `edit`, `notes`, `resolved`, and `model`. The full-file diff is used instead of reconstructing the line edit; both are equivalent per the bridge contract. No change is applied when `changed` is false. The extension timeout is 180 seconds (the backend Ollama request timeout is 120 seconds). Errors appear in the Outdated Checker output channel.
- Timings depend on hardware and model availability. No model weights are bundled.

## Tests

Run `npm test` inside `vscode-extension` (Node 18+ and Python available). This uses mock Python subprocesses to check process reuse and the fixer JSON interface. From the repository root run `uv run python vscode-extension/tests/test_checker.py` to test detector caching. For full integration, use the merged backend, actual ONNX files and Ollama, then test a deprecated API in the VS Code development host. No npm dependencies or compilation are required.
