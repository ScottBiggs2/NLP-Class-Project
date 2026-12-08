const vscode = require('vscode');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

function pythonPath(root, config) {
    const configured = config.get('pythonPath');
    if (configured) return configured;
    const windows = process.platform === 'win32';
    const local = path.join(root, '.venv', windows ? 'Scripts/python.exe' : 'bin/python');
    return fs.existsSync(local) ? local : (windows ? 'python' : 'python3');
}

const readline = require('readline');
const DEFAULT_FACTORY = 'outdated_checker.detector.onnx_detector:default_detector';
let worker;

function stopChecker() {
    if (worker) worker.stop(new Error('Checker stopped'));
}

// Resolve symlinks/junctions so an install linked from ~/.vscode/extensions still finds the repo.
function repoRoot(extensionPath) {
    try { return path.dirname(fs.realpathSync(extensionPath)); } catch { return path.dirname(extensionPath); }
}

function runChecker(extensionPath, code, config) {
    const root = repoRoot(extensionPath);
    const python = pythonPath(root, config);
    const factory = config.get('detectorFactory') ?? DEFAULT_FACTORY;
    const key = JSON.stringify([root, python, factory]);
    if (worker && worker.key !== key) stopChecker();
    if (!worker) {
        const child = spawn(python, ['-u', path.join(extensionPath, 'checker.py'), '--server'], {
            cwd: root, windowsHide: true
        });
        const queue = [];
        let stderr = '';
        const current = {key, queue, child, stop(error) {
            if (worker === current) worker = undefined;
            for (const item of queue.splice(0)) {
                clearTimeout(item.timer);
                item.reject(error);
            }
            child.kill();
        }};
        worker = current;
        child.stderr.setEncoding('utf8');
        child.stderr.on('data', chunk => { stderr = (stderr + chunk).slice(-8000); });
        child.on('error', error => current.stop(error));
        child.on('close', status => current.stop(new Error(stderr.trim() || `Checker exited with ${status}`)));
        child.stdin.on('error', error => current.stop(error));
        readline.createInterface({input: child.stdout}).on('line', line => {
            const item = queue.shift();
            if (!item) return;
            clearTimeout(item.timer);
            try {
                const result = JSON.parse(line);
                if (result.error) throw new Error(result.error);
                if (!Array.isArray(result.findings)) throw new Error('Expected findings array');
                item.resolve(result.findings);
            } catch (error) { item.reject(error); }
        });
    }
    const current = worker;
    return new Promise((resolve, reject) => {
        const timer = setTimeout(() => current.stop(new Error('Checker timed out')), 120000);
        current.queue.push({resolve, reject, timer});
        current.child.stdin.write(JSON.stringify({code, detectorFactory: factory}) + '\n', 'utf8');
    });
}

function runFixer(extensionPath, code, finding, config) {
    const root = repoRoot(extensionPath);
    return new Promise((resolve, reject) => {
        const child = spawn(pythonPath(root, config), ['-m', 'outdated_checker.fixer.bridge'], {
            cwd: root, windowsHide: true,
            env: {...process.env, PYTHONPATH: [path.join(root, 'src'), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter)}
        });
        let stdout = '', stderr = '';
        const timer = setTimeout(() => { child.kill(); reject(new Error('Fixer timed out')); }, 180000);
        child.stdout.setEncoding('utf8');
        child.stderr.setEncoding('utf8');
        child.stdout.on('data', chunk => { stdout += chunk; });
        child.stderr.on('data', chunk => { stderr += chunk; });
        child.stdin.on('error', () => {});
        child.on('error', error => { clearTimeout(timer); reject(error); });
        child.on('close', status => {
            clearTimeout(timer);
            if (status !== 0) return reject(new Error(stderr.trim() || `Fixer exited with ${status}`));
            try {
                const result = JSON.parse(stdout);
                if (typeof result.changed !== 'boolean' || typeof result.fixed_code !== 'string') throw new Error('Invalid fixer response');
                resolve(result);
            } catch (error) { reject(error); }
        });
        const model = config.get('fixerModel');
        child.stdin.end(JSON.stringify(model ? {code, finding, model} : {code, finding}), 'utf8');
    });
}

// Python AST columns count UTF-8 bytes; VS Code uses UTF-16 offsets.
function position(document, line, column) {
    const index = Math.max(0, Math.min(document.lineCount - 1, line - 1));
    const bytes = Buffer.from(document.lineAt(index).text, 'utf8');
    const offset = bytes.subarray(0, Math.max(0, column)).toString('utf8').length;
    return new vscode.Position(index, offset);
}

function activate(context) {
    const diagnostics = vscode.languages.createDiagnosticCollection('outdatedChecker');
    const output = vscode.window.createOutputChannel('Outdated Checker');
    const pending = new Map();
    const savedFindings = new Map();
    let next = 0;
    const previews = new Map();
    const fixing = new Set();
    context.subscriptions.push(vscode.workspace.registerTextDocumentContentProvider('outdated-preview', {
        provideTextDocumentContent(uri) { return previews.get(uri.toString()) || ''; }
    }));

    async function fix(uri, version, finding) {
        if (!vscode.workspace.isTrusted) return;
        const document = vscode.workspace.textDocuments.find(d => d.uri.toString() === uri.toString());
        if (!document || document.version !== version || document.isClosed) {
            return vscode.window.showWarningMessage('File changed. Check it again before fixing.');
        }
        const key = uri.toString();
        if (fixing.has(key)) return;
        fixing.add(key);
        const original = document.getText();
        const fresh = () => !document.isClosed && document.version === version && document.getText() === original;
        const preview = vscode.Uri.from({scheme: 'outdated-preview', path: `/fix-${++next}.py`});
        try {
            const result = await vscode.window.withProgress({location: vscode.ProgressLocation.Notification, title: 'Generating Qwen fix...'},
                () => runFixer(context.extensionPath, original, finding, vscode.workspace.getConfiguration('outdatedChecker', uri)));
            const notes = Array.isArray(result.notes) ? result.notes.join(' ') : (result.notes || '');
            if (notes) output.appendLine(notes);
            if (!result.changed || result.fixed_code === original) return vscode.window.showInformationMessage(`No usable fix. ${notes}`);
            if (!fresh()) return vscode.window.showWarningMessage('File changed while generating fix. Check again.');
            previews.set(preview.toString(), result.fixed_code);
            await vscode.commands.executeCommand('vscode.diff', uri, preview, `Qwen fix: ${finding.old_api}`);
            const choice = await vscode.window.showInformationMessage(`${result.resolved === false ? 'API may still be outdated. ' : ''}Review the diff before applying. ${notes}`, 'Apply Fix', 'Cancel');
            if (choice !== 'Apply Fix') return;
            if (!fresh()) return vscode.window.showWarningMessage('File changed. Fix was not applied.');
            const edit = new vscode.WorkspaceEdit();
            edit.replace(uri, new vscode.Range(document.positionAt(0), document.positionAt(original.length)), result.fixed_code);
            if (!await vscode.workspace.applyEdit(edit)) throw new Error('Could not apply fix');
            await check(document);
        } catch (error) {
            output.appendLine(String(error));
            vscode.window.showErrorMessage(`Qwen fixer: ${error.message}. The fixer loads the DPO model from HuggingFace on first use (needs: uv sync --extra ml).`);
        } finally {
            fixing.delete(key);
            previews.delete(preview.toString());
        }
    }

    async function check(document, manual = false) {
        if (!document || document.languageId !== 'python' || !vscode.workspace.isTrusted) return;
        const key = document.uri.toString();
        const ticket = ++next;
        const version = document.version;
        pending.set(key, ticket);
        try {
            const findings = await runChecker(context.extensionPath, document.getText(), vscode.workspace.getConfiguration('outdatedChecker', document.uri));
            if (pending.get(key) !== ticket || document.version !== version || document.isClosed) return;
            const entries = findings.map(f => {
                const range = new vscode.Range(position(document, f.line, f.col), position(document, f.end_line, f.end_col));
                const diagnostic = new vscode.Diagnostic(range, f.message || `${f.old_api} is outdated`, vscode.DiagnosticSeverity.Warning);
                diagnostic.source = 'Outdated Checker';
                diagnostic.code = f.old_api;
                return {diagnostic, finding: f};
            });
            savedFindings.set(key, {version, entries});
            diagnostics.set(document.uri, entries.map(e => e.diagnostic));
            if (manual) vscode.window.showInformationMessage(`Outdated Checker: ${entries.length} warning(s)`);
        } catch (error) {
            if (pending.get(key) !== ticket || document.version !== version) return;
            diagnostics.delete(document.uri);
            savedFindings.delete(key);
            output.appendLine(String(error));
            if (manual) vscode.window.showErrorMessage(`Outdated Checker: ${error.message}`);
            else vscode.window.setStatusBarMessage('Outdated Checker failed; see Output', 5000);
        } finally {
            if (pending.get(key) === ticket) pending.delete(key);
        }
    }

    function clear(document) {
        const key = document.uri.toString();
        pending.delete(key);
        savedFindings.delete(key);
        diagnostics.delete(document.uri);
    }

    context.subscriptions.push(diagnostics, output, {dispose: stopChecker},
        vscode.commands.registerCommand('outdatedChecker.fix', fix),
        vscode.commands.registerCommand('outdatedChecker.check', () => check(vscode.window.activeTextEditor?.document, true)),
        vscode.commands.registerCommand('outdatedChecker.showSuggestion', finding => {
            vscode.window.showInformationMessage(`${finding.old_api}: ${finding.message || finding.new_api || 'Review the library documentation.'}`);
        }),
        vscode.workspace.onDidSaveTextDocument(doc => check(doc)),
        vscode.workspace.onDidOpenTextDocument(doc => check(doc)),
        vscode.workspace.onDidChangeTextDocument(event => { if (event.contentChanges.length) clear(event.document); }),
        vscode.workspace.onDidCloseTextDocument(clear),
        vscode.languages.registerCodeActionsProvider({language: 'python'}, {
            provideCodeActions(document, range, context) {
                const state = savedFindings.get(document.uri.toString());
                if (!state || state.version !== document.version) return [];
                return state.entries.filter(e => e.diagnostic.range.intersection(range) && context.diagnostics.some(d => d.source === 'Outdated Checker' && d.code === e.diagnostic.code && d.range.isEqual(e.diagnostic.range))).map(e => {
                    const f = e.finding;
                    const action = new vscode.CodeAction(`Fix with Qwen: ${f.new_api || f.old_api}`, vscode.CodeActionKind.QuickFix);
                    action.diagnostics = [e.diagnostic];
                    action.command = {command: 'outdatedChecker.fix', title: 'Fix with Qwen', arguments: [document.uri, state.version, f]};
                    return action;
                });
            }
        }, {providedCodeActionKinds: [vscode.CodeActionKind.QuickFix]})
    );
    for (const doc of vscode.workspace.textDocuments) check(doc);
}

function deactivate() { stopChecker(); }
module.exports = {activate, deactivate, runChecker, runFixer, stopChecker, position};
