/* Interactive explorer for the TARDIS SN Ic spectral emulator.
 *
 * The ONNX graph has every pre/post-processing step baked in: it takes the 18
 * physical parameters in exactly the units listed in metadata.json and returns
 * flux and flux uncertainty in units of metadata.flux_scale. Nothing in this
 * file rescales the parameters or the output flux. */

'use strict';

// Pin to 1.18: newer releases only ship threaded WASM, which never finishes
// loading on GitHub Pages (no cross-origin isolation / SharedArrayBuffer).
const ORT_VERSION = '1.18.0';
const ORT_DIST = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

const MODEL_URL = 'emulator.onnx';
const METADATA_URL = 'metadata.json';

const DEFAULT_VARIED_PARAM = 'mass_He';
const DEFAULT_N_STEPS = 15;
const MAX_PANELS = 3;
const UPDATE_DEBOUNCE_MS = 200;

// wavelength ticks as plain numbers instead of 10^x
const WAVELENGTH_TICKS = [3000, 4000, 5000, 6000, 8000, 10000, 15000, 20000];

// plotly's "Rainbow" scale, kept here so the lines and the colorbar match exactly
const RAINBOW = [
	[0.0, [150, 0, 90]],
	[0.125, [0, 0, 200]],
	[0.25, [0, 25, 255]],
	[0.375, [0, 152, 255]],
	[0.5, [44, 255, 150]],
	[0.625, [151, 255, 0]],
	[0.75, [255, 234, 0]],
	[0.875, [255, 111, 0]],
	[1.0, [255, 0, 0]],
];
const RAINBOW_PLOTLY = RAINBOW.map(([t, c]) => [t, `rgb(${c[0]},${c[1]},${c[2]})`]);

const STATE = {
	meta: null,
	session: null,
	baseline: [],
	histograms: [],
	panels: [],
	panelCounter: 0,
	updateTimer: null,
	running: false,
	pending: false,
};

/* ------------------------------------------------------------------ helpers */

function clamp(value, low, high) {
	return Math.min(high, Math.max(low, value));
}

function linspace(low, high, n) {
	if (n === 1) return [0.5 * (low + high)];
	const step = (high - low) / (n - 1);
	return Array.from({ length: n }, (_, i) => low + i * step);
}

/** Sweep values across the prior range, log-spaced for the log-sampled parameters. */
function parameterGrid(index, n) {
	const low = STATE.meta.prior_min[index];
	const high = STATE.meta.prior_max[index];
	if (!STATE.meta.is_log[index]) return linspace(low, high, n);
	return linspace(Math.log10(low), Math.log10(high), n).map((v) => Math.pow(10, v));
}

function formatNumber(value) {
	if (!isFinite(value)) return '';
	if (value === 0) return '0';
	const magnitude = Math.abs(value);
	if (magnitude >= 1e5 || magnitude < 1e-3) return value.toExponential(3);
	return String(Number(value.toPrecision(5)));
}

/** Y-axis label: emulator flux is returned in units of metadata.flux_scale. */
function fluxAxisTitle() {
	const scale = STATE.meta.flux_scale;
	if (typeof scale === 'number' && scale > 0 && scale !== 1) {
		const exp = Math.round(Math.log10(scale));
		if (Math.abs(scale / Math.pow(10, exp) - 1) < 1e-6) {
			return `Flux (10<sup>${exp}</sup> erg s<sup>-1</sup> \u212B<sup>-1</sup>)`;
		}
	}
	return 'Flux';
}

/** Parameter label without the trailing unit, for plot titles. */
function shortLabel(index) {
	const label = STATE.meta.param_labels[index];
	const unit = STATE.meta.param_units[index];
	if (!unit) return label;
	return label.replace(new RegExp(`\\s*\\(${unit.replace(/[/()]/g, '\\$&')}\\)$`), '');
}

function rainbowColor(t, alpha) {
	const x = clamp(t, 0, 1);
	let i = 0;
	while (i < RAINBOW.length - 2 && x > RAINBOW[i + 1][0]) i += 1;
	const [t0, c0] = RAINBOW[i];
	const [t1, c1] = RAINBOW[i + 1];
	const f = t1 === t0 ? 0 : (x - t0) / (t1 - t0);
	const channel = (k) => Math.round(c0[k] + f * (c1[k] - c0[k]));
	return `rgba(${channel(0)},${channel(1)},${channel(2)},${alpha})`;
}

function showError(message) {
	const banner = document.getElementById('error-banner');
	banner.textContent = message;
	banner.hidden = false;
}

function showStatus(busy) {
	document.getElementById('status-badge').hidden = !busy;
}

/* --------------------------------------------------------------- model setup */

async function fetchModel(url, onProgress) {
	const response = await fetch(url);
	if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);

	const total = Number(response.headers.get('content-length')) || 0;
	if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());

	const reader = response.body.getReader();
	const chunks = [];
	let received = 0;
	for (;;) {
		const { done, value } = await reader.read();
		if (done) break;
		chunks.push(value);
		received += value.length;
		onProgress(Math.min(1, received / total));
	}

	const bytes = new Uint8Array(received);
	let offset = 0;
	chunks.forEach((chunk) => {
		bytes.set(chunk, offset);
		offset += chunk.length;
	});
	return bytes;
}

async function createSession() {
	// the wasm binaries are not vendored next to this page, so point ORT at the CDN
	ort.env.wasm.wasmPaths = ORT_DIST;
	// github pages is not cross-origin isolated, so SharedArrayBuffer/threads are unavailable
	ort.env.wasm.numThreads = 1;
	ort.env.wasm.proxy = false;
	ort.env.logLevel = 'error';

	const bytes = await fetchModel(MODEL_URL, (fraction) => {
		document.getElementById('progress-bar').style.width = `${(100 * fraction).toFixed(0)}%`;
	});
	document.getElementById('loading-message').textContent = 'Starting the emulator\u2026';
	return ort.InferenceSession.create(bytes, {
		executionProviders: ['wasm'],
		graphOptimizationLevel: 'all',
	});
}

/**
 * Run the emulator on a batch of parameter sets.
 * @param {number[][]} rows physical parameters, in metadata.json units
 * @returns {Promise<Float32Array>} flux, row-major (rows.length x n_wavelength)
 */
async function runEmulator(rows) {
	const nParams = STATE.meta.n_params;
	const input = new Float32Array(rows.length * nParams);
	rows.forEach((row, i) => input.set(row, i * nParams));

	const tensor = new ort.Tensor('float32', input, [rows.length, nParams]);
	const output = await STATE.session.run({ params: tensor });
	return output.flux.data;
}

/* ----------------------------------------------------- baseline / histograms */

/* Filled step outline rather than a bar trace: bar widths are given in data units,
 * which does not survive the log-spaced bins of the log-sampled parameters. */
function baselineHistogramTrace(index) {
	const { counts, bin_edges: edges } = STATE.meta.histograms[STATE.meta.param_names[index]];
	return {
		type: 'scatter',
		mode: 'lines',
		line: { shape: 'hv', color: '#9fbccb', width: 0.8 },
		fill: 'tozeroy',
		fillcolor: '#c9d9e1',
		x: edges,
		y: counts.concat(counts[counts.length - 1]),
		hoverinfo: 'skip',
	};
}

function histogramAxisRange(index) {
	const { bin_edges: edges } = STATE.meta.histograms[STATE.meta.param_names[index]];
	const low = Math.min(STATE.meta.prior_min[index], edges[0]);
	const high = Math.max(STATE.meta.prior_max[index], edges[edges.length - 1]);
	if (!STATE.meta.is_log[index]) {
		const pad = 0.02 * (high - low);
		return [low - pad, high + pad];
	}
	const logLow = Math.log10(low);
	const logHigh = Math.log10(high);
	const pad = 0.02 * (logHigh - logLow);
	return [logLow - pad, logHigh + pad];
}

/** Baseline value for shape x coordinates (always physical/data values). */
function shapeCoordinate(index, value) {
	return value;
}

function valueFromShapeCoordinate(index, coordinate) {
	return coordinate;
}

function buildHistogram(index) {
	const grid = document.getElementById('histogram-grid');

	const card = document.createElement('div');
	card.className = 'hist-card';
	card.innerHTML = `
		<div class="hist-label">${STATE.meta.param_labels[index]}</div>
		<div class="hist-plot"></div>
		<div class="hist-value"><input type="number" step="any" /></div>`;
	grid.appendChild(card);

	const plot = card.querySelector('.hist-plot');
	const input = card.querySelector('input');
	const value = STATE.baseline[index];
	const coordinate = shapeCoordinate(index, value);

	const layout = {
		margin: { l: 6, r: 6, t: 4, b: 22 },
		height: 108,
		showlegend: false,
		paper_bgcolor: 'rgba(0,0,0,0)',
		plot_bgcolor: 'rgba(0,0,0,0)',
		font: { family: 'Source Sans Pro, Helvetica, Arial, sans-serif', size: 9, color: '#777' },
		xaxis: {
			type: STATE.meta.is_log[index] ? 'log' : 'linear',
			range: histogramAxisRange(index),
			fixedrange: true,
			showgrid: false,
			zeroline: false,
			ticks: 'outside',
			ticklen: 3,
			nticks: 4,
			linecolor: '#ccc',
			showline: true,
		},
		yaxis: {
			fixedrange: true,
			showgrid: false,
			zeroline: false,
			showticklabels: false,
			rangemode: 'tozero',
		},
		shapes: [
			{
				type: 'line',
				xref: 'x',
				yref: 'paper',
				x0: coordinate,
				x1: coordinate,
				y0: 0,
				y1: 1,
				line: { color: '#c0392b', width: 2.5 },
			},
		],
	};

	Plotly.newPlot(plot, [baselineHistogramTrace(index)], layout, {
		displayModeBar: false,
		responsive: true,
		edits: { shapePosition: true },
	});

	const entry = { plot, input, syncing: false };
	STATE.histograms[index] = entry;

	input.value = formatNumber(value);
	input.addEventListener('change', () => {
		const parsed = Number(input.value);
		if (!isFinite(parsed)) {
			input.value = formatNumber(STATE.baseline[index]);
			return;
		}
		setBaselineValue(index, parsed);
	});

	// dragging emits plotly_relayouting continuously and plotly_relayout on release
	plot.on('plotly_relayouting', (event) => {
		if (entry.syncing) return;
		const coordinate = draggedCoordinate(event);
		if (coordinate === null) return;
		const dragged = clamp(
			valueFromShapeCoordinate(index, coordinate),
			STATE.meta.prior_min[index],
			STATE.meta.prior_max[index]
		);
		STATE.baseline[index] = dragged;
		input.value = formatNumber(dragged);
		scheduleUpdate();
	});
	plot.on('plotly_relayout', (event) => {
		if (entry.syncing) return;
		const coordinate = draggedCoordinate(event);
		if (coordinate === null) return;
		setBaselineValue(index, valueFromShapeCoordinate(index, coordinate));
	});
}

function draggedCoordinate(event) {
	if (!event) return null;
	if (typeof event['shapes[0].x0'] === 'number') return event['shapes[0].x0'];
	if (Array.isArray(event.shapes) && event.shapes[0] && typeof event.shapes[0].x0 === 'number') {
		return event.shapes[0].x0;
	}
	return null;
}

/** Single source of truth for a baseline parameter: clamps, syncs the UI, triggers a refresh. */
function setBaselineValue(index, value, options = {}) {
	const clamped = clamp(value, STATE.meta.prior_min[index], STATE.meta.prior_max[index]);
	STATE.baseline[index] = clamped;

	const entry = STATE.histograms[index];
	entry.input.value = formatNumber(clamped);

	const coordinate = shapeCoordinate(index, clamped);
	entry.syncing = true;
	Plotly.relayout(entry.plot, { 'shapes[0].x0': coordinate, 'shapes[0].x1': coordinate })
		.catch(() => {})
		.then(() => {
			entry.syncing = false;
		});

	if (!options.silent) scheduleUpdate();
}

function resetBaseline() {
	STATE.meta.default_params.forEach((value, index) => {
		setBaselineValue(index, value, { silent: true });
	});
	scheduleUpdate();
}

/* --------------------------------------------------------- comparison panels */

function panelLayout(panel) {
	const index = panel.paramIndex;
	const isLog = STATE.meta.is_log[index];
	const low = STATE.meta.prior_min[index];
	const high = STATE.meta.prior_max[index];

	const colorbar = {
		title: { text: STATE.meta.param_labels[index], side: 'right', font: { size: 11 } },
		thickness: 12,
		len: 0.92,
		outlinewidth: 0,
		tickfont: { size: 10 },
	};
	if (isLog) {
		const tickvals = [];
		const ticktext = [];
		for (let k = Math.ceil(Math.log10(low)); k <= Math.floor(Math.log10(high)); k += 1) {
			tickvals.push(k);
			ticktext.push(`10<sup>${k}</sup>`);
		}
		colorbar.tickvals = tickvals;
		colorbar.ticktext = ticktext;
	}

	return {
		margin: { l: 62, r: 20, t: 42, b: 52 },
		height: 430,
		title: {
			text: `Varying ${shortLabel(index)}`,
			font: { size: 14, color: '#333' },
			x: 0.02,
			xanchor: 'left',
		},
		font: { family: 'Source Sans Pro, Helvetica, Arial, sans-serif', size: 11, color: '#555' },
		paper_bgcolor: '#fff',
		plot_bgcolor: '#fff',
		hovermode: 'closest',
		showlegend: true,
		legend: {
			x: 0.99,
			y: 0.99,
			xanchor: 'right',
			yanchor: 'top',
			bgcolor: 'rgba(255,255,255,0.75)',
			borderwidth: 0,
			font: { size: 10 },
		},
		coloraxis: {
			colorscale: RAINBOW_PLOTLY,
			cmin: isLog ? Math.log10(low) : low,
			cmax: isLog ? Math.log10(high) : high,
			showscale: true,
			colorbar,
		},
		xaxis: {
			type: 'log',
			title: { text: 'Rest wavelength (\u212B)', font: { size: 12 } },
			range: [Math.log10(3000), Math.log10(24000)],
			tickvals: WAVELENGTH_TICKS,
			ticktext: WAVELENGTH_TICKS.map(String),
			ticks: 'outside',
			showline: true,
			linecolor: '#ccc',
			mirror: true,
			gridcolor: '#f0f0f0',
			zeroline: false,
		},
		yaxis: {
			type: 'log',
			title: { text: fluxAxisTitle(), font: { size: 12 } },
			ticks: 'outside',
			showline: true,
			linecolor: '#ccc',
			mirror: true,
			gridcolor: '#f0f0f0',
			zeroline: false,
			exponentformat: 'power',
		},
	};
}

function buildPanel(paramIndex) {
	STATE.panelCounter += 1;
	const container = document.getElementById('panel-container');

	const options = STATE.meta.param_labels
		.map((label, i) => `<option value="${i}"${i === paramIndex ? ' selected' : ''}>${label}</option>`)
		.join('');

	const card = document.createElement('div');
	card.className = 'panel';
	card.innerHTML = `
		<div class="panel-controls">
			<label>Vary <select class="param-select">${options}</select></label>
			<label>Steps <input class="steps" type="number" min="2" max="40" step="1" value="${DEFAULT_N_STEPS}" /></label>
			<span class="spacer"></span>
			<button type="button" class="remove">Remove</button>
		</div>
		<div class="panel-plot"></div>`;
	container.appendChild(card);

	const panel = {
		id: STATE.panelCounter,
		card,
		plot: card.querySelector('.panel-plot'),
		paramIndex,
		nSteps: DEFAULT_N_STEPS,
		initialized: false,
	};
	STATE.panels.push(panel);

	card.querySelector('.param-select').addEventListener('change', (event) => {
		panel.paramIndex = Number(event.target.value);
		scheduleUpdate();
	});

	const steps = card.querySelector('.steps');
	steps.addEventListener('change', () => {
		const parsed = Math.round(Number(steps.value));
		panel.nSteps = isFinite(parsed) ? clamp(parsed, 2, 40) : DEFAULT_N_STEPS;
		steps.value = String(panel.nSteps);
		scheduleUpdate();
	});

	card.querySelector('.remove').addEventListener('click', () => removePanel(panel));

	refreshPanelControls();
	return panel;
}

function removePanel(panel) {
	Plotly.purge(panel.plot);
	panel.card.remove();
	STATE.panels = STATE.panels.filter((other) => other !== panel);
	refreshPanelControls();
}

function refreshPanelControls() {
	document.getElementById('add-panel').disabled = STATE.panels.length >= MAX_PANELS;
	const onlyOne = STATE.panels.length <= 1;
	STATE.panels.forEach((panel) => {
		panel.card.querySelector('.remove').disabled = onlyOne;
	});
}

/** One batched call per panel: row 0 is the baseline, rows 1..N the swept values. */
async function updatePanel(panel) {
	const index = panel.paramIndex;
	const nWave = STATE.meta.n_wavelength;
	const values = parameterGrid(index, panel.nSteps);

	const rows = [STATE.baseline.slice()];
	values.forEach((value) => {
		const row = STATE.baseline.slice();
		row[index] = value;
		rows.push(row);
	});

	const flux = await runEmulator(rows);

	const spectrum = (row) => flux.subarray(row * nWave, (row + 1) * nWave);

	const isLog = STATE.meta.is_log[index];
	const traces = values.map((value, i) => {
		const fraction = values.length === 1 ? 0.5 : i / (values.length - 1);
		return {
			type: 'scatter',
			mode: 'lines',
			x: STATE.meta.wavelength,
			y: spectrum(i + 1),
			line: { color: rainbowColor(fraction, 0.55), width: 1.3 },
			name: formatNumber(value),
			hovertemplate: `${shortLabel(index)} = ${formatNumber(value)}<br>%{x:.0f} \u212B<extra></extra>`,
			showlegend: false,
		};
	});

	traces.push({
		type: 'scatter',
		mode: 'lines',
		x: STATE.meta.wavelength,
		y: spectrum(0),
		line: { color: '#000', width: 1.1 },
		name: 'Baseline',
		hovertemplate: `Baseline<br>%{x:.0f} \u212B<extra></extra>`,
	});

	// invisible trace that carries the colorbar for the swept parameter
	traces.push({
		type: 'scatter',
		mode: 'markers',
		x: [STATE.meta.wavelength[0]],
		y: [flux[0]],
		marker: {
			coloraxis: 'coloraxis',
			color: [isLog ? Math.log10(values[0]) : values[0]],
			size: 0.1,
			opacity: 0,
		},
		hoverinfo: 'skip',
		showlegend: false,
	});

	const layout = panelLayout(panel);
	SpectraUploads.addTraces(traces, layout, { x: STATE.meta.wavelength, y: spectrum(0) });
	const config = {
		responsive: true,
		displaylogo: false,
		modeBarButtonsToRemove: ['select2d', 'lasso2d'],
	};
	if (panel.initialized) {
		await Plotly.react(panel.plot, traces, layout, config);
	} else {
		await Plotly.newPlot(panel.plot, traces, layout, config);
		panel.initialized = true;
	}
}

/* -------------------------------------------------------------- update cycle */

function scheduleUpdate() {
	clearTimeout(STATE.updateTimer);
	STATE.updateTimer = setTimeout(runUpdate, UPDATE_DEBOUNCE_MS);
}

async function runUpdate() {
	if (!STATE.session) return;
	if (STATE.running) {
		STATE.pending = true;
		return;
	}
	STATE.running = true;
	showStatus(true);
	try {
		for (const panel of STATE.panels) {
			await updatePanel(panel);
		}
	} catch (error) {
		console.error(error);
		showError(`The emulator failed to evaluate: ${error.message}`);
	} finally {
		STATE.running = false;
		showStatus(false);
	}
	if (STATE.pending) {
		STATE.pending = false;
		runUpdate();
	}
}

/* --------------------------------------------------------------------- setup */

async function main() {
	try {
		const response = await fetch(METADATA_URL);
		if (!response.ok) throw new Error(`metadata.json: ${response.status} ${response.statusText}`);
		STATE.meta = await response.json();
	} catch (error) {
		document.getElementById('loading-overlay').classList.add('hidden');
		showError(`Could not load the emulator metadata (${error.message}).`);
		return;
	}

	STATE.baseline = STATE.meta.default_params.slice();
	STATE.meta.param_names.forEach((_, index) => buildHistogram(index));

	try {
		STATE.session = await createSession();
	} catch (error) {
		console.error(error);
		document.getElementById('loading-overlay').classList.add('hidden');
		showError(
			`Could not load the emulator (${error.message}). ` +
				'A browser with WebAssembly support and access to the jsDelivr CDN is required.'
		);
		return;
	}

	const defaultIndex = Math.max(0, STATE.meta.param_names.indexOf(DEFAULT_VARIED_PARAM));
	buildPanel(defaultIndex);

	document.getElementById('add-panel').addEventListener('click', () => {
		if (STATE.panels.length >= MAX_PANELS) return;
		buildPanel(defaultIndex);
		scheduleUpdate();
	});
	document.getElementById('reset-baseline').addEventListener('click', resetBaseline);

	await runUpdate();
	document.getElementById('loading-overlay').classList.add('hidden');
}

main();

SpectraUploads.init(() => STATE.meta.wavelength, scheduleUpdate);
