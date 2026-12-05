const test = require('node:test');
const assert = require('node:assert/strict');
const Module = require('node:module');
const originalLoad = Module._load;
Module._load = function(name, ...args) {
    if (name === 'vscode') return {Position: class {constructor(line, character) {this.line = line; this.character = character;}}};
    return originalLoad.call(this, name, ...args);
};
const {position, runChecker} = require('../extension');
Module._load = originalLoad;
const path = require('node:path');
const extensionPath = path.resolve(__dirname, '..');
const config = {get: key => key === 'pythonPath' ? process.env.CHECKER_PYTHON : ''};

test('convert UTF-8 AST offset into UTF-16 editor offset', () => {
    const prefix = 'x = "é😀"; y = ';
    const doc = {lineCount: 1, lineAt: () => ({text: prefix + 'np.int(3)'})};
    const result = position(doc, 1, Buffer.byteLength(prefix));
    assert.equal(result.line, 0);
    assert.equal(result.character, prefix.length);
});

test('bridge returns actual rule findings', async () => {
    const result = await runChecker(extensionPath, 'import numpy as np\nx = np.int(3)', config);
    assert.equal(result.length, 1);
    assert.equal(result[0].old_api, 'numpy.int');
    assert.equal(result[0].line, 2);
});

test('bridge returns no warnings for current code', async () => {
    assert.deepEqual(await runChecker(extensionPath, 'x = int(3)', config), []);
});
