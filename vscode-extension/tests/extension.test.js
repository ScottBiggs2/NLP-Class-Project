const test = require('node:test');
const assert = require('node:assert/strict');
const Module = require('module');
const fs = require('fs');
const os = require('os');
const path = require('path');
const original = Module._load;
Module._load = function(name, ...args) {
    if (name === 'vscode') return {Position: class { constructor(line, character) { Object.assign(this, {line, character}); } }};
    return original.call(this, name, ...args);
};
const {runChecker, runFixer, stopChecker, position} = require('../extension');
Module._load = original;

test('UTF-8 offsets convert to UTF-16', () => {
    const doc = {lineCount: 1, lineAt: () => ({text: '你好x'})};
    assert.equal(position(doc, 1, 6).character, 2);
});

test('persistent checker reuses process and fixer uses full JSON request', async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'checker-test-'));
    const ext = path.join(root, 'vscode-extension');
    fs.mkdirSync(ext);
    fs.writeFileSync(path.join(ext, 'checker.py'), `import json,sys,os\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({'findings':[{'pid':os.getpid(),'code':r['code'],'factory':r['detectorFactory']}]}),flush=True)\n`);
    const pkg = path.join(root, 'src', 'outdated_checker', 'fixer');
    fs.mkdirSync(pkg, {recursive:true});
    fs.writeFileSync(path.join(pkg,'bridge.py'), `import json,sys\nr=json.load(sys.stdin)\nprint(json.dumps({'changed':True,'fixed_code':r['code']+'# fixed','notes':[r['finding']['old_api']]}))\n`);
    const config = {get: () => undefined};
    try {
        const [a,b] = await Promise.all([runChecker(ext,'one',config),runChecker(ext,'two',config)]);
        assert.equal(a[0].pid,b[0].pid);
        assert.equal(b[0].code,'two');
        assert.match(a[0].factory,/onnx_detector/);
        const fix = await runFixer(ext,'one',{old_api:'np.old'},config);
        assert.equal(fix.fixed_code,'one# fixed');
        assert.deepEqual(fix.notes,['np.old']);
    } finally { stopChecker(); fs.rmSync(root,{recursive:true,force:true}); }
});
