# Outdated AI Code Checker — VS Code extension

This is the first extension framework for the CS 6120 project. It uses the existing Python RuleDetector and Finding schema. It checks Python files when opened or saved, shows warnings and offers a Quick Fix action that displays the replacement recommendation. It does not execute the Python source being checked.

## Run locally

1. From the repository root run `uv sync` (Python 3.10+). Alternatively install the project in a Python virtual environment with `python -m pip install -e .`.
2. Open the **vscode-extension** directory itself in VS Code (`code vscode-extension` or File > Open Folder).
3. Trust the project folder if prompted. Press F5 and select Run Outdated Checker Extension if needed.
4. In the Extension Development Host, open `tests/fixtures/sample_old.py` from the original repository. Save it. Expect four warnings. Open Problems or hover over a warning, then use Ctrl+. (macOS Cmd+.) to review the suggested replacement.
5. To run manually, use the command palette and select Outdated Checker: Check Current File.

The extension uses plain JavaScript; no npm install or compilation is required. If Python is not found, set `outdatedChecker.pythonPath` to the full executable path for your environment. Errors appear in the Outdated Checker output channel. The extension must remain inside the repository to find the backend and configs.

## Backend integration

`checker.py` accepts JSON on stdin (`code`, optional `detectorFactory`) and returns a JSON array using the existing `Finding` schema. Diagnostics convert AST byte offsets into VS Code UTF-16 offsets. The default detector is the rule baseline. When CodeBERT is ready, a teammate can supply a zero-argument factory returning an implementation of `Detector.predict(code)` and set `outdatedChecker.detectorFactory` to `module:factory`. The factory and detector must not print logs to stdout (use stderr). This setting loads Python code, so only configure trusted modules. Each check currently starts a Python subprocess; persistent model serving and latency optimization remain future work.

Quick Fix currently shows the replacement guidance instead of modifying source: replacements such as DataFrame.append and read_csv(error_bad_lines=...) require context and cannot safely be implemented as a string replacement. When Qwen and the retriever are ready, connect the existing `Retriever.retrieve` and `Fixer.fix` protocols to an on-demand action, preview the resulting code, and apply it only after user confirmation. No AI fixer or CodeBERT weights are included in this framework.

## Tests

From the repository root: `uv run pytest`.
From `vscode-extension`: `npm test` (Node 18+; uses built-in test runner and a mocked VS Code API). To test the bridge directly from the repository root: `uv run python vscode-extension/tests/test_checker.py`.
