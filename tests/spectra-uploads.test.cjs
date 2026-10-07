const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const source = fs.readFileSync('assets/js/spectra-uploads.js', 'utf8');
function setup(withUnits = false) {
 const element = () => ({ children: [], style: {}, textContent: '', disabled: false,
  append(...items) { this.children.push(...items); }, replaceChildren() { this.children = []; },
  setAttribute() {}, addEventListener(event, fn) { this[event] = fn; }, focus() {},
  querySelectorAll() { return this.children.map(row => row.children[1]); }
 });
 const elements = Object.fromEntries(['spectra-files', 'spectra-list', 'spectra-status'].map(id => [id, element()]));
 if (withUnits) elements['spectra-angstroms'] = {checked: false};
 const api = vm.runInNewContext(source + '\nSpectraUploads;', { document: {getElementById: id => elements[id], createElement: element} });
 api.init(() => [1, 2, 3], () => {});
 const upload = async (...texts) => {
  elements['spectra-files'].files = texts.map((text, i) => ({name: `spectrum-${i}.txt`, size: text.length, text: async () => text}));
  await elements['spectra-files'].change();
 };
 const plot = (level = 10) => {
  const baseline = {x: [1, 2, 3], y: [level, level, level]};
  const traces = [baseline];
  const layout = {xaxis: {range: [0, Math.log10(3)]}, yaxis: {}};
  api.addTraces(traces, layout, baseline);
  return {traces, layout};
 };
 return {api, elements, upload, plot};
}
test('plain text parser accepts spaces, comma, comments, scientific notation; rejects invalid data', () => {
 const {api} = setup();
 assert.equal(api.parse('# comment\n3, 3e-1\n1 2\n2 0')[0][0], 1);
 for (const text of ['1,\n2,3', 'wave flux\n1 2', '1 2 3\n2 3', '1 NaN\n2 3', '1 2\n1 4', '-1 2\n2 4', '1 2']) assert.throws(() => api.parse(text));
});
test('leading spaces and tabs in columns are ignored for whitespace and comma delimiters', async () => {
 for (const text of [
  '  wavelength   flux\n   1    2  \n\t 2 \t 3   ',
  '  wavelength,  flux\r\n   1 ,   2  \r\n\t 2 , \t 3   '
 ]) {
  const {api, upload, plot, elements} = setup();
  assert.equal(JSON.stringify(api.parse(text)), '[[1,2],[2,3]]');
  await upload(text);
  assert.equal(elements['spectra-status'].textContent, '');
  assert.equal(plot().traces.length, 2);
 }
});
test('leading text is skipped, but invalid rows after data starts retain their line numbers', () => {
 const {api} = setup();
 for (const header of ['wavelength flux', 'Observed spectrum\nEpoch: 12 days\nwavelength,flux']) {
  const rows = api.parse(`${header}\r\n# comment\r\n\r\n1,2\r\n2,3`);
  assert.equal(JSON.stringify(rows), '[[1,2],[2,3]]');
 }
 assert.throws(() => api.parse('Header\n1 2\nwave flux\n2 3'), /Line 3:/);
 assert.throws(() => api.parse('Header\n1 2\n2 invalid\n3 4'), /Line 3:/);
 assert.throws(() => api.parse('Header\n-1 2\n1 2\n2 3'), /Line 2:/);
 assert.throws(() => api.parse('Header\n1 2 3\n1 2\n2 3'), /Line 2:/);
 assert.throws(() => api.parse('Only text\nwavelength flux'), /at least two/);
});
test('NaN lines are skipped anywhere, case-insensitively, without hiding other invalid data', async () => {
 const {api, upload, plot, elements} = setup();
 const text = ' NaN 0\n1 2\n 2, nan\nNaN,3\n2 3\n3 4 # NaN\n4 nAn';
 assert.equal(JSON.stringify(api.parse(text)), '[[1,2],[2,3]]');
 await upload(text);
 assert.equal(elements['spectra-status'].textContent, '');
 assert.equal(plot().traces.length, 2);
 assert.throws(() => api.parse('1 2\n2 NaN\n3 banana\n4 5'), /Line 3:/);
 assert.throws(() => api.parse('1 2\n2 NaN'), /at least two/);
});
test('single spectrum mean-matches panel baseline and centers its mean; recalculates per panel', async () => {
 const {upload, plot} = setup();
 await upload('1 1\n2 2\n3 3');
 for (const level of [10, 100]) {
  const {traces, layout} = plot(level);
  assert.equal(traces.length, 2);
  assert.ok(Math.abs(traces[1].y.reduce((s, y) => s + y, 0) / 3 - level) < 1e-10);
  assert.ok(Math.abs((layout.yaxis.range[0] + layout.yaxis.range[1]) / 2 - Math.log10(level)) < 1e-10);
 }
});
test('NIR checkbox converts Angstrom batches to micrometers without changing earlier uploads', async () => {
 const {upload, plot, elements} = setup(true);
 const units = elements['spectra-angstroms'];
 await upload('1 1\n2 2\n3 3');
 units.checked = true;
 const pending = upload('Observed spectrum\nwavelength flux\n10000 1\n20000 2\n30000 3', '10000 2\n20000 4\n30000 6');
 units.checked = false;
 await pending;
 const {traces} = plot();
 assert.equal(elements['spectra-status'].textContent, '');
 assert.equal(traces.length, 4);
 for (const trace of traces.slice(1)) assert.deepEqual(Array.from(trace.x), [1, 2, 3]);
});
test('maximum three, offsets stay in bounds, delete reflows, reload clears', async () => {
 const {upload, plot, elements} = setup();
 const text = '1 1\n2 2\n3 3';
 await upload(text, text);
 let result = plot();
 assert.ok(result.traces[1].y[1] > 10 && result.traces[2].y[1] < 10);
 await upload(text);
 result = plot();
 assert.ok(Math.abs(result.traces[1].y[1] - 10) < 1e-10);
 assert.ok(result.traces[2].y[1] > 10 && result.traces[3].y[1] < 10);
 for (const trace of result.traces) for (const y of trace.y) assert.ok(Math.log10(y) >= result.layout.yaxis.range[0] && Math.log10(y) <= result.layout.yaxis.range[1]);
 assert.equal(elements['spectra-files'].disabled, true);
 await upload(text);
 assert.equal(plot().traces.length, 4);
 assert.match(elements['spectra-status'].textContent, /at most/);
 elements['spectra-list'].children[0].children[1].onclick();
 assert.equal(plot().traces.length, 3);
 assert.equal(elements['spectra-files'].disabled, false);
 assert.equal(setup().plot().traces.length, 1);
});
test('invalid and nonoverlapping files fail visibly, valid batch members load; log gaps preserved', async () => {
 const {upload, plot, elements} = setup();
 await upload('1 1\n2 0\n3 3', '10 1\n20 2', 'broken');
 assert.equal(plot().traces.length, 2);
 assert.equal(plot().traces[1].y[1], null);
 assert.match(elements['spectra-status'].textContent, /wavelength range/);
 assert.match(elements['spectra-status'].textContent, /at least two wavelength\/flux rows/);
});
