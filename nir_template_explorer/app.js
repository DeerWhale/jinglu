/* Interactive explorer for the Lu et al. 2023 NIR Type Ia spectral template.
 *
 * Spectra are bilinear interpolations of a regular (epoch, sBV) cube evaluated
 * from BYOST.get_Lu2023_NIR_template (PCA + ONNX GPR). */

'use strict';

const METADATA_URL = 'metadata.json';
const UPDATE_DEBOUNCE_MS = 60;
const AA_PER_UM = 1e4;
const WAVE_UM_MIN = 0.8;
const WAVE_UM_MAX = 2.4;
const WAVELENGTH_TICKS_UM = [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4];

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
const SBV_DIVERGING = [
	[0.0, [103, 0, 31]],
	[0.2, [178, 24, 43]],
	[0.35, [239, 138, 98]],
	[0.5, [148, 138, 166]],
	[0.65, [67, 147, 195]],
	[0.8, [33, 102, 172]],
	[1.0, [5, 48, 97]],
];

function scaleToPlotly(scale) {
	return scale.map(([t, c]) => [t, `rgb(${c[0]},${c[1]},${c[2]})`]);
}

function paramScale(index) {
	return index === 1 ? SBV_DIVERGING : RAINBOW;
}

const STATE = {
	meta: null,
	cube: null,
	waveUm: [],
	baseline: [],
	inputs: [],
	panels: [],
	coverageReady: false,
	coverageSyncing: false,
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

function formatNumber(value, digits = 1) {
	if (!isFinite(value)) return '';
	return Number(value).toFixed(digits);
}

function roundToDisplay(value) {
	return Number(Number(value).toFixed(1));
}

function positiveFlux(flux) {
	return Array.from(flux, (v) => (v > 0 ? v : null));
}

function shortLabel(index) {
	return index === 0 ? 'Epoch' : 'sBV';
}

function baselineLabel() {
	return (
		`Baseline (epoch = ${formatNumber(STATE.baseline[0])}, ` +
		`sBV = ${formatNumber(STATE.baseline[1])})`
	);
}

function colorFromScale(scale, t, alpha) {
	const x = clamp(t, 0, 1);
	let i = 0;
	while (i < scale.length - 2 && x > scale[i + 1][0]) i += 1;
	const [t0, c0] = scale[i];
	const [t1, c1] = scale[i + 1];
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

function binCenters(edges) {
	return edges.slice(0, -1).map((left, i) => 0.5 * (left + edges[i + 1]));
}

/* --------------------------------------------------------------- data load */

async function fetchBinary(url, onProgress) {
	const response = await fetch(url);
	if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);

	const total = Number(response.headers.get('content-length')) || 0;
	if (!response.body || !total) {
		onProgress(1);
		return new Uint8Array(await response.arrayBuffer());
	}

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

/** Locate the grid bracket around `value`. Returns [i0, i1, t] with t in [0, 1]. */
function findBracket(grid, value) {
	const n = grid.length;
	if (value <= grid[0]) return [0, 0, 0];
	if (value >= grid[n - 1]) return [n - 1, n - 1, 0];
	let lo = 0;
	let hi = n - 1;
	while (hi - lo > 1) {
		const mid = (lo + hi) >> 1;
		if (grid[mid] <= value) lo = mid;
		else hi = mid;
	}
	const span = grid[hi] - grid[lo];
	const t = span === 0 ? 0 : (value - grid[lo]) / span;
	return [lo, hi, t];
}

/** Bilinear interpolation of the (epoch, sBV) flux cube. */
function spectrumAt(epoch, sBV) {
	const epochGrid = STATE.meta.grid.epoch;
	const sbvGrid = STATE.meta.grid.sBV;
	const nSBV = STATE.meta.grid.n_sBV;
	const nWave = STATE.meta.n_wavelength;
	const [i0, i1, tx] = findBracket(epochGrid, epoch);
	const [j0, j1, ty] = findBracket(sbvGrid, sBV);
	const w00 = (1 - tx) * (1 - ty);
	const w10 = tx * (1 - ty);
	const w01 = (1 - tx) * ty;
	const w11 = tx * ty;
	const cube = STATE.cube;
	const index = (i, j) => (i * nSBV + j) * nWave;
	const a = index(i0, j0);
	const b = index(i1, j0);
	const c = index(i0, j1);
	const d = index(i1, j1);
	const out = new Float32Array(nWave);
	for (let k = 0; k < nWave; k += 1) {
		out[k] = w00 * cube[a + k] + w10 * cube[b + k] + w01 * cube[c + k] + w11 * cube[d + k];
	}
	return out;
}

/* ----------------------------------------------------- baseline inputs */

function bindBaselineInput(index, input) {
	const entry = { el: input, syncing: false };
	STATE.inputs[index] = entry;
	input.value = formatNumber(STATE.baseline[index]);
	input.min = STATE.meta.prior_min[index];
	input.max = STATE.meta.prior_max[index];
	input.addEventListener('change', () => {
		if (entry.syncing) return;
		const parsed = Number(input.value);
		if (!isFinite(parsed)) {
			input.value = formatNumber(STATE.baseline[index]);
			return;
		}
		setBaselineValue(index, parsed);
	});
}

function setBaselineValue(index, value, options = {}) {
	const clamped = clamp(value, STATE.meta.prior_min[index], STATE.meta.prior_max[index]);
	STATE.baseline[index] = clamped;

	const entry = STATE.inputs[index];
	if (entry) {
		entry.syncing = true;
		entry.el.value = formatNumber(clamped);
		entry.syncing = false;
	}

	if (!options.silent) {
		syncCoverageMarker();
		scheduleUpdate();
	}
}

function resetBaseline() {
	STATE.meta.default_params.forEach((value, index) => {
		setBaselineValue(index, roundToDisplay(value), { silent: true });
	});
	syncCoverageMarker();
	scheduleUpdate();
}

/* ---------------------------------------------------------- 2-D coverage */

function coverageLayout() {
	return {
		margin: { l: 58, r: 18, t: 52, b: 52 },
		height: 520,
		title: {
			text: 'Training-sample coverage in (epoch, sBV)',
			font: { size: 14, color: '#333' },
			x: 0.02,
			xanchor: 'left',
		},
		font: { family: 'Source Sans Pro, Helvetica, Arial, sans-serif', size: 11, color: '#555' },
		paper_bgcolor: '#fff',
		plot_bgcolor: '#fff',
		showlegend: false,
		xaxis: {
			title: { text: 'Epoch (rest-frame days from B-band maximum)', font: { size: 12 } },
			range: [-16, 102],
			ticks: 'outside',
			showline: true,
			linecolor: '#ccc',
			mirror: true,
			gridcolor: '#f4f4f4',
			zeroline: false,
			domain: [0, 0.82],
		},
		yaxis: {
			title: { text: 'Color stretch sBV', font: { size: 12 } },
			range: [0.48, 1.32],
			ticks: 'outside',
			showline: true,
			linecolor: '#ccc',
			mirror: true,
			gridcolor: '#f4f4f4',
			zeroline: false,
			domain: [0, 0.78],
		},
		xaxis2: {
			matches: 'x',
			domain: [0, 0.82],
			anchor: 'y2',
			showticklabels: false,
			showline: true,
			linecolor: '#ccc',
			ticks: '',
			zeroline: false,
			gridcolor: '#f4f4f4',
		},
		yaxis2: {
			domain: [0.82, 1],
			anchor: 'x2',
			range: [0, histogramPeak('epoch') * 1.15],
			fixedrange: true,
			showticklabels: false,
			showline: true,
			linecolor: '#ccc',
			ticks: '',
			zeroline: false,
			gridcolor: '#f4f4f4',
		},
		xaxis3: {
			domain: [0.86, 1],
			anchor: 'y3',
			range: [0, histogramPeak('sBV') * 1.15],
			fixedrange: true,
			showticklabels: false,
			showline: true,
			linecolor: '#ccc',
			ticks: '',
			zeroline: false,
			gridcolor: '#f4f4f4',
		},
		yaxis3: {
			matches: 'y',
			domain: [0, 0.78],
			anchor: 'x3',
			showticklabels: false,
			showline: true,
			linecolor: '#ccc',
			ticks: '',
			zeroline: false,
			gridcolor: '#f4f4f4',
		},
		uirevision: 'coverage',
		shapes: coverageShapes(),
		annotations: [
			{
				text: 'drag histogram lines or click the map',
				xref: 'paper',
				yref: 'paper',
				x: 0.99,
				y: 0.99,
				xanchor: 'right',
				yanchor: 'top',
				showarrow: false,
				font: { size: 10, color: '#888' },
			},
		],
	};
}

function histogramPeak(name) {
	return Math.max(1, ...STATE.meta.histograms[name].counts);
}

function coverageShapes() {
	const epoch = STATE.baseline[0];
	const sbv = STATE.baseline[1];
	const epochPeak = histogramPeak('epoch') * 1.08;
	const sbvPeak = histogramPeak('sBV') * 1.08;
	return [
		{
			type: 'line',
			xref: 'x',
			yref: 'y',
			x0: epoch,
			x1: epoch,
			y0: 0.48,
			y1: 1.32,
			line: { color: '#c0392b', width: 1.6, dash: 'dot' },
			editable: false,
		},
		{
			type: 'line',
			xref: 'x',
			yref: 'y',
			x0: -16,
			x1: 102,
			y0: sbv,
			y1: sbv,
			line: { color: '#c0392b', width: 1.6, dash: 'dot' },
			editable: false,
		},
		{
			type: 'line',
			xref: 'x2',
			yref: 'y2',
			x0: epoch,
			x1: epoch,
			y0: 0,
			y1: epochPeak,
			line: { color: '#c0392b', width: 2.5 },
			editable: true,
		},
		{
			type: 'line',
			xref: 'x3',
			yref: 'y3',
			x0: 0,
			x1: sbvPeak,
			y0: sbv,
			y1: sbv,
			line: { color: '#c0392b', width: 2.5 },
			editable: true,
		},
	];
}

function coverageDraggedParam(event) {
	if (!event) return null;

	const read = (key) => (typeof event[key] === 'number' ? event[key] : null);
	const epochX = read('shapes[2].x0') ?? read('shapes[0].x0');
	if (epochX !== null) return { index: 0, value: epochX };
	const sbvY = read('shapes[3].y0') ?? read('shapes[1].y0');
	if (sbvY !== null) return { index: 1, value: sbvY };

	if (Array.isArray(event.shapes)) {
		const epochBar = event.shapes[2];
		const sbvBar = event.shapes[3];
		if (epochBar && typeof epochBar.x0 === 'number' && Math.abs(epochBar.x0 - STATE.baseline[0]) > 1e-6) {
			return { index: 0, value: epochBar.x0 };
		}
		if (sbvBar && typeof sbvBar.y0 === 'number' && Math.abs(sbvBar.y0 - STATE.baseline[1]) > 1e-6) {
			return { index: 1, value: sbvBar.y0 };
		}
	}
	return null;
}

function buildCoveragePlot() {
	const hist2d = STATE.meta.hist2d;
	const z = hist2d.counts[0].map((_, j) => hist2d.counts.map((row) => row[j]));
	const text = z.map((row) => row.map((value) => (value > 0 ? String(value) : '')));

	const epochHist = STATE.meta.histograms.epoch;
	const sbvHist = STATE.meta.histograms.sBV;

	const traces = [
		{
			type: 'heatmap',
			x: hist2d.epoch_edges,
			y: hist2d.sBV_edges,
			z,
			text,
			texttemplate: '%{text}',
			textfont: { size: 10, color: '#3d4f5a' },
			colorscale: [
				[0, '#f7fbff'],
				[0.35, '#c6dbef'],
				[0.7, '#6baed6'],
				[1, '#2171b5'],
			],
			zmin: 0,
			zmax: Math.max(1, ...hist2d.counts.flat()),
			hovertemplate: 'epoch %{x:.1f} d<br>sBV %{y:.1f}<br>%{z} spectra<extra></extra>',
			colorbar: {
				title: { text: 'N', side: 'right', font: { size: 11 } },
				thickness: 12,
				len: 0.72,
				y: 0.39,
				outlinewidth: 0,
				tickfont: { size: 10 },
			},
			xgap: 1,
			ygap: 1,
		},
		{
			type: 'bar',
			x: binCenters(epochHist.bin_edges),
			y: epochHist.counts,
			width: epochHist.bin_edges[1] - epochHist.bin_edges[0],
			marker: { color: '#9fbccb' },
			hoverinfo: 'skip',
			xaxis: 'x2',
			yaxis: 'y2',
		},
		{
			type: 'bar',
			x: sbvHist.counts,
			y: binCenters(sbvHist.bin_edges),
			width: sbvHist.bin_edges[1] - sbvHist.bin_edges[0],
			orientation: 'h',
			marker: { color: '#9fbccb' },
			hoverinfo: 'skip',
			xaxis: 'x3',
			yaxis: 'y3',
		},
		{
			type: 'scatter',
			mode: 'markers',
			x: [STATE.baseline[0]],
			y: [STATE.baseline[1]],
			marker: { color: '#c0392b', size: 10, symbol: 'x', line: { width: 2 } },
			hovertemplate: 'Baseline<br>epoch %{x:.1f} d<br>sBV %{y:.1f}<extra></extra>',
			name: 'baseline',
		},
	];

	const plot = document.getElementById('coverage-plot');
	Plotly.newPlot(plot, traces, coverageLayout(), {
		responsive: true,
		displaylogo: false,
		edits: { shapePosition: true },
		modeBarButtonsToRemove: ['select2d', 'lasso2d', 'lasso', 'select'],
	});
	STATE.coverageReady = true;

	const onCoverageDrag = (event, finalize) => {
		if (STATE.coverageSyncing) return;
		const dragged = coverageDraggedParam(event);
		if (!dragged) return;
		if (finalize) {
			setBaselineValue(dragged.index, dragged.value);
			return;
		}
		const clamped = clamp(
			dragged.value,
			STATE.meta.prior_min[dragged.index],
			STATE.meta.prior_max[dragged.index],
		);
		STATE.baseline[dragged.index] = clamped;
		const entry = STATE.inputs[dragged.index];
		if (entry) entry.el.value = formatNumber(clamped);
		Plotly.restyle(plot, { x: [[STATE.baseline[0]]], y: [[STATE.baseline[1]]] }, [3]).catch(() => {});
		scheduleUpdate();
	};
	plot.on('plotly_relayouting', (event) => onCoverageDrag(event, false));
	plot.on('plotly_relayout', (event) => onCoverageDrag(event, true));

	plot.on('plotly_click', (event) => {
		if (!event.points || !event.points.length) return;
		const point = event.points.find((p) => p.data.type === 'heatmap') || event.points[0];
		if (typeof point.x !== 'number' || typeof point.y !== 'number') return;
		setBaselineValue(0, point.x, { silent: true });
		setBaselineValue(1, point.y, { silent: true });
		syncCoverageMarker();
		scheduleUpdate();
	});

	document.getElementById('coverage-caption').textContent =
		`Source: CSP-II FIRE NIR spectra with measured epoch and sBV` +
		` · bin counts labelled on occupied cells`;
}

function syncCoverageMarker() {
	if (!STATE.coverageReady) return;
	const plot = document.getElementById('coverage-plot');
	STATE.coverageSyncing = true;
	Plotly.relayout(plot, { shapes: coverageShapes() })
		.catch(() => {})
		.then(() => {
			STATE.coverageSyncing = false;
		});
	Plotly.restyle(plot, { x: [[STATE.baseline[0]]], y: [[STATE.baseline[1]]] }, [3]).catch(() => {});
}

/* --------------------------------------------------------- comparison panels */

function panelLayout(panel) {
	const index = panel.paramIndex;
	const low = STATE.meta.prior_min[index];
	const high = STATE.meta.prior_max[index];
	const other = 1 - index;

	return {
		margin: { l: 62, r: 20, t: 42, b: 52 },
		height: 430,
		title: {
			text: `Varying ${shortLabel(index)} at fixed ${shortLabel(other)} = ${formatNumber(STATE.baseline[other])}`,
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
			bgcolor: 'rgba(255,255,255,0.82)',
			borderwidth: 0,
			font: { size: 10 },
		},
		coloraxis: {
			colorscale: scaleToPlotly(paramScale(index)),
			cmin: low,
			cmax: high,
			showscale: true,
			colorbar: {
				title: { text: STATE.meta.param_labels[index], side: 'right', font: { size: 11 } },
				thickness: 12,
				len: 0.92,
				outlinewidth: 0,
				tickfont: { size: 10 },
				tickformat: '.1f',
			},
		},
		xaxis: {
			type: 'log',
			title: { text: 'Rest wavelength (\u03bcm)', font: { size: 12 } },
			range: [Math.log10(WAVE_UM_MIN), Math.log10(WAVE_UM_MAX)],
			tickmode: 'array',
			tickvals: WAVELENGTH_TICKS_UM,
			ticktext: WAVELENGTH_TICKS_UM.map((v) => v.toFixed(1)),
			ticks: 'outside',
			showline: true,
			linecolor: '#ccc',
			mirror: true,
			gridcolor: '#f0f0f0',
			zeroline: false,
		},
		yaxis: {
			type: 'log',
			title: { text: 'Template flux (arbitrary units)', font: { size: 12 } },
			ticks: 'outside',
			showline: true,
			linecolor: '#ccc',
			mirror: true,
			gridcolor: '#f0f0f0',
			zeroline: false,
		},
	};
}

function buildPanel(paramIndex) {
	const container = document.getElementById('panel-container');
	const nSteps = STATE.meta.default_n_steps || 20;

	const card = document.createElement('div');
	card.className = 'panel';
	card.innerHTML = `
		<div class="panel-controls">
			<span class="panel-fixed"></span>
			<label>Steps <input class="steps" type="number" min="2" max="40" step="1" value="${nSteps}" /></label>
			<span class="spacer"></span>
		</div>
		<div class="panel-plot"></div>`;
	container.appendChild(card);

	const panel = {
		card,
		plot: card.querySelector('.panel-plot'),
		fixedLabel: card.querySelector('.panel-fixed'),
		paramIndex,
		nSteps,
		initialized: false,
	};
	STATE.panels.push(panel);

	const steps = card.querySelector('.steps');
	steps.addEventListener('change', () => {
		const parsed = Math.round(Number(steps.value));
		panel.nSteps = isFinite(parsed) ? clamp(parsed, 2, 40) : nSteps;
		steps.value = String(panel.nSteps);
		scheduleUpdate();
	});

	return panel;
}

function updatePanel(panel) {
	const index = panel.paramIndex;
	const other = 1 - index;
	const values = linspace(STATE.meta.prior_min[index], STATE.meta.prior_max[index], panel.nSteps);
	const wave = STATE.waveUm;

	panel.fixedLabel.textContent =
		`Fixed ${shortLabel(other)} = ${formatNumber(STATE.baseline[other])}` +
		STATE.meta.param_units[other].replace(/^(.+)$/, ' $1');

	const traces = values.map((value, i) => {
		const fraction = values.length === 1 ? 0.5 : i / (values.length - 1);
		const params = STATE.baseline.slice();
		params[index] = value;
		return {
			type: 'scatter',
			mode: 'lines',
			x: wave,
			y: positiveFlux(spectrumAt(params[0], params[1])),
			line: { color: colorFromScale(paramScale(index), fraction, index === 1 ? 0.7 : 0.55), width: 1.3 },
			name: formatNumber(value),
			hovertemplate: `${shortLabel(index)} = ${formatNumber(value)}<br>%{x:.2f} \u03bcm<extra></extra>`,
			showlegend: false,
		};
	});

	traces.push({
		type: 'scatter',
		mode: 'lines',
		x: wave,
		y: positiveFlux(spectrumAt(STATE.baseline[0], STATE.baseline[1])),
		line: { color: '#000', width: 1.6 },
		name: baselineLabel(),
		hovertemplate: `${baselineLabel()}<br>%{x:.2f} \u03bcm<extra></extra>`,
	});

	const colorY = traces[0].y.find((v) => v != null) ?? 1;
	traces.push({
		type: 'scatter',
		mode: 'markers',
		x: [wave[0]],
		y: [colorY],
		marker: {
			coloraxis: 'coloraxis',
			color: [values[0]],
			size: 0.1,
			opacity: 0,
		},
		hoverinfo: 'skip',
		showlegend: false,
	});

	const layout = panelLayout(panel);
	SpectraUploads.addTraces(traces, layout, { x: STATE.waveUm, y: positiveFlux(spectrumAt(STATE.baseline[0], STATE.baseline[1])) });
	const config = {
		responsive: true,
		displaylogo: false,
		modeBarButtonsToRemove: ['select2d', 'lasso2d'],
	};
	if (panel.initialized) {
		return Plotly.react(panel.plot, traces, layout, config);
	}
	return Plotly.newPlot(panel.plot, traces, layout, config).then(() => {
		panel.initialized = true;
	});
}

/* -------------------------------------------------------------- update cycle */

function scheduleUpdate() {
	clearTimeout(STATE.updateTimer);
	STATE.updateTimer = setTimeout(runUpdate, UPDATE_DEBOUNCE_MS);
}

async function runUpdate() {
	if (!STATE.cube) return;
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
		showError(`The template failed to evaluate: ${error.message}`);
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
		STATE.waveUm = STATE.meta.wavelength.map((angstrom) => angstrom / AA_PER_UM);
	} catch (error) {
		document.getElementById('loading-overlay').classList.add('hidden');
		showError(`Could not load the template metadata (${error.message}).`);
		return;
	}

	STATE.baseline = STATE.meta.default_params.map(roundToDisplay);
	bindBaselineInput(0, document.getElementById('baseline-epoch'));
	bindBaselineInput(1, document.getElementById('baseline-sbv'));
	buildCoveragePlot();

	try {
		document.getElementById('loading-message').textContent = 'Downloading the template grid\u2026';
		const bytes = await fetchBinary(STATE.meta.flux_file, (fraction) => {
			document.getElementById('progress-bar').style.width = `${(100 * fraction).toFixed(0)}%`;
		});
		STATE.cube = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
		const expected = STATE.meta.flux_shape.reduce((a, b) => a * b, 1);
		if (STATE.cube.length !== expected) {
			throw new Error(`flux cube length ${STATE.cube.length} != ${expected}`);
		}
	} catch (error) {
		console.error(error);
		document.getElementById('loading-overlay').classList.add('hidden');
		showError(`Could not load the template grid (${error.message}).`);
		return;
	}

	buildPanel(1);
	buildPanel(0);

	document.getElementById('reset-baseline').addEventListener('click', resetBaseline);

	await runUpdate();
	document.getElementById('loading-overlay').classList.add('hidden');
}

main();

SpectraUploads.init(() => STATE.waveUm, scheduleUpdate);
