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

function runChecker(extensionPath, code, config) {
    return new Promise((resolve, reject) => {
        const root = path.dirname(extensionPath);
        const child = spawn(pythonPath(root, config), [path.join(extensionPath, 'checker.py')], {
            cwd: root, windowsHide: true
        });
        let stdout = '', stderr = '';
        const timer = setTimeout(() => {
            child.kill();
            reject(new Error('Checker timed out'));
        }, 30000);
        child.stdout.setEncoding('utf8');
        child.stderr.setEncoding('utf8');
        child.stdout.on('data', chunk => { stdout += chunk; });
        child.stderr.on('data', chunk => { stderr += chunk; });
        child.stdin.on('error', () => {});
        child.on('error', error => { clearTimeout(timer); reject(error); });
        child.on('close', status => {
            clearTimeout(timer);
            if (status !== 0) return reject(new Error(stderr.trim() || `Python exited with ${status}`));
            try {
                const findings = JSON.parse(stdout);
                if (!Array.isArray(findings)) throw new Error('Expected a list of findings');
                resolve(findings);
            } catch (error) { reject(error); }
        });
        child.stdin.end(JSON.stringify({code, detectorFactory: config.get('detectorFactory') || ''}), 'utf8');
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

    context.subscriptions.push(diagnostics, output,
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
                    const action = new vscode.CodeAction(`Review replacement: ${f.new_api || f.old_api}`, vscode.CodeActionKind.QuickFix);
                    action.diagnostics = [e.diagnostic];
                    action.command = {command: 'outdatedChecker.showSuggestion', title: 'Review replacement', arguments: [f]};
                    return action;
                });
            }
        }, {providedCodeActionKinds: [vscode.CodeActionKind.QuickFix]})
    );
    for (const doc of vscode.workspace.textDocuments) check(doc);
}

function deactivate() {}
module.exports = {activate, deactivate, runChecker, position};
