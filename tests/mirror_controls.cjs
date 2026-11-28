const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const test = require('node:test');
const source = fs.readFileSync(require('node:path').join(__dirname,'../launcher/static/app.js'),'utf8');
const code = source.slice(source.indexOf('let mirrorSettings = null;'), source.indexOf('async function loadCatalog()'));
function page(fetchJson) {
  let change;
  const classes = new Set();
  const elements = {
    useMirror:{checked:false,disabled:true,addEventListener:(event,fn)=>{assert.equal(event,'change');change=fn;}},
    mirrorStatus:{textContent:'',classList:{add:name=>classes.add(name),remove:name=>classes.delete(name)}},
  };
  const context = vm.createContext({elements,fetchJson});vm.runInContext(code,context);
  return {elements,classes,load:()=>context.loadMirrorSettings(),change:()=>change()};
}
test('loads saved switch and sends desired mode to the API',async()=>{
  const requests=[];
  const ui=page(async(url,options)=>{requests.push([url,options]);return {use_mirror:Boolean(options),send_tokens:false,civitai:''};});
  await ui.load();assert.equal(ui.elements.useMirror.checked,false);assert.equal(ui.elements.useMirror.disabled,false);
  ui.elements.useMirror.checked=true;await ui.change();
  assert.equal(requests[1][0],'/api/network-settings');assert.equal(requests[1][1].method,'PUT');
  assert.deepEqual(JSON.parse(requests[1][1].body),{use_mirror:true});
  assert.equal(ui.elements.useMirror.checked,true);assert.match(ui.elements.mirrorStatus.textContent,/Mirror mode/);
});
test('busy or failed save restores the confirmed switch and shows an error',async()=>{
  const ui=page(async(url,options)=>{if(options)throw new Error('Wait for active downloads');return {use_mirror:false};});
  await ui.load();ui.elements.useMirror.checked=true;await ui.change();
  assert.equal(ui.elements.useMirror.checked,false);assert.equal(ui.elements.useMirror.disabled,false);
  assert.match(ui.elements.mirrorStatus.textContent,/Wait for active downloads/);assert(ui.classes.has('is-error'));
});
test('unavailable settings never enable an uninitialized toggle',async()=>{
  const ui=page(async()=>{throw new Error('offline');});await ui.load();
  assert.equal(ui.elements.useMirror.disabled,true);assert.match(ui.elements.mirrorStatus.textContent,/offline/);
});
