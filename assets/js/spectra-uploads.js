/* Local, page-lifetime spectrum comparisons. No persistence or network calls. */
'use strict';
const SpectraUploads = (() => {
	const colors = ['#a33775', '#176b91', '#986015'];
	const spectra = [];
	const MAX_BYTES = 5 * 1024 * 1024;
	function parse(text) {
		const rows = [];
		for (const [i, raw] of text.split(/\r?\n/).entries()) {
			if (/\bnan\b/i.test(raw)) continue;
			const line = raw.replace(/#.*/, '').trim();
			if (!line) continue;
			const fields = line.includes(',') ? line.split(',').map(s => s.trim()) : line.split(/\s+/);
			const values = fields.map(Number);
			// Skip introductory text and column headers only before the data starts.
			if (!rows.length && values.some(Number.isNaN)) continue;
			if (fields.length !== 2 || fields.some(s => !s) || !values.every(Number.isFinite) || values[0] <= 0) {
				throw new Error(`Line ${i + 1}: expected two numbers (positive wavelength, linear flux).`);
			}
			rows.push(values);
			if (rows.length > 100000) throw new Error('Use at most 100,000 rows per spectrum.');
		}
		rows.sort((a, b) => a[0] - b[0]);
		if (rows.length < 2) throw new Error('Provide at least two wavelength/flux rows.');
		if (rows.some((r, i) => i && r[0] === rows[i - 1][0])) throw new Error('Wavelengths must be unique.');
		return rows;
	}
	function init(getWave, update) {
		const input = document.getElementById('spectra-files');
		const angstroms = document.getElementById('spectra-angstroms');
		const list = document.getElementById('spectra-list');
		const status = document.getElementById('spectra-status');
		const draw = () => {
			list.replaceChildren();
			for (const spectrum of spectra) {
				const row = document.createElement('li');
				const label = document.createElement('span');
				label.textContent = spectrum.name;
				label.style.color = spectrum.color;
				const button = document.createElement('button');
				button.type = 'button';
				button.className = 'secondary';
				button.textContent = 'Delete';
				button.setAttribute('aria-label', `Delete ${spectrum.name}`);
				button.onclick = () => {
					spectra.splice(spectra.indexOf(spectrum), 1);
					status.textContent = '';
					draw(); update(); input.focus();
				};
				row.append(label, button); list.append(row);
			}
			input.disabled = spectra.length === 3;
		};
		input.addEventListener('change', async () => {
			const files = Array.from(input.files);
			const wavelengthScale = angstroms?.checked ? 1 / 10000 : 1;
			status.textContent = '';
			if (files.length + spectra.length > 3) {
				status.textContent = `Choose at most ${3 - spectra.length} more spectra.`;
				input.value = ''; return;
			}
			input.disabled = true;
			// Prevent deletion while a batch is being read so capacity stays predictable.
			list.querySelectorAll('button').forEach(button => { button.disabled = true; });
			const errors = [];
			for (const file of files) {
				try {
					if (file.size > MAX_BYTES) throw new Error('Use a file smaller than 5 MB.');
					const rows = parse(await file.text());
					for (const row of rows) row[0] *= wavelengthScale;
					const wave = getWave();
					const overlap = rows.filter(r => r[0] >= wave[0] && r[0] <= wave[wave.length - 1] && r[1] > 0);
					if (overlap.length < 2) throw new Error('Need at least two positive-flux points within the template wavelength range. Check wavelength units.');
					spectra.push({ name: file.name, rows, color: colors.find(c => !spectra.some(s => s.color === c)) });
				} catch (error) { errors.push(`${file.name}: ${error.message}`); }
			}
			input.value = ''; draw(); status.textContent = errors.join(' '); update();
		});
	}
	function addTraces(traces, layout, baseline) {
		if (!spectra.length) return;
		const wave = baseline.x;
		const flux = baseline.y;
		const minWave = Math.max(wave[0], 10 ** layout.xaxis.range[0]);
		const maxWave = Math.min(wave[wave.length - 1], 10 ** layout.xaxis.range[1]);
		const overlays = spectra.map(spectrum => {
			let j = 0;
			const samples = [];
			for (const [x, y] of spectrum.rows) {
				if (x < minWave || x > maxWave || y <= 0) continue;
				while (j < wave.length - 2 && wave[j + 1] < x) j++;
				if (!(flux[j] > 0 && flux[j + 1] > 0)) continue;
				const t = (x - wave[j]) / (wave[j + 1] - wave[j]);
				samples.push([y, flux[j] * (1 - t) + flux[j + 1] * t]);
			}
			if (samples.length < 2) return null;
			// Divide before summing to avoid overflowing on large but finite input fluxes.
			const mean = samples.reduce((s, p) => s + p[0] / samples.length, 0);
			const target = samples.reduce((s, p) => s + p[1] / samples.length, 0);
			const normalized = spectrum.rows.map(([x, y]) => x >= minWave && x <= maxWave && y > 0 ? (y / mean) * target : null);
			return { spectrum, normalized, target };
		}).filter(Boolean);
		if (!overlays.length) return;
		const center = overlays.reduce((s, o) => s + Math.log10(o.target) / overlays.length, 0);
		let halfRange = 0.5;
		for (const trace of traces) {
			for (let i = 0; i < trace.y.length; i++) {
				if (trace.x[i] >= minWave && trace.x[i] <= maxWave && trace.y[i] > 0) {
					halfRange = Math.max(halfRange, Math.abs(Math.log10(trace.y[i]) - center) / 0.9);
				}
			}
		}
		const positions = overlays.length === 1 ? [0] : overlays.length === 2 ? [0.28, -0.28] : [0, 0.28, -0.28];
		for (const [i, overlay] of overlays.entries()) {
			for (const y of overlay.normalized) {
				if (y > 0) halfRange = Math.max(halfRange, Math.abs(Math.log10(y) - center) / (0.9 - Math.abs(positions[i])));
			}
		}
		layout.yaxis.range = [center - halfRange, center + halfRange];
		layout.yaxis.autorange = false;
		for (const [i, { spectrum, normalized }] of overlays.entries()) {
			const offset = positions[i] * halfRange;
			traces.push({
				type: 'scatter', mode: 'markers',
				x: spectrum.rows.map(r => r[0]),
				y: normalized.map(y => y > 0 ? 10 ** (Math.log10(y) + offset) : null),
				marker: { color: spectrum.color, size: 4 },
				name: spectrum.name.replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`),
				hovertemplate: '%{x:.4g}<br>Scaled flux: %{y:.4g}<extra>%{fullData.name}</extra>',
			});
		}
	}
	return { init, addTraces, parse };
})();
