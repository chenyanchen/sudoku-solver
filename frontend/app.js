// Sudoku Solver Frontend Application

const I18N = window.I18N || {};
// Where the page and the API live; both empty on our server (see i18n.render).
const SITE = window.SITE || { prefix: '', api: '' };

// Localized string with {name} placeholders filled from `values`.
function t(key, values = {}) {
    return (I18N[key] || key).replace(/\{(\w+)\}/g, (_, name) => values[name] ?? '');
}

// Rows and columns of a box, by the size of the grid. A 16x16 grid's values 10-16 are shown as A-G.
const BOXES = { 6: [2, 3], 9: [3, 3], 16: [4, 4] };
const SYMBOLS = '123456789ABCDEFG';
const symbol = (value) => (value ? SYMBOLS[value - 1] : '');

// Value of a typed character in a grid of `size`, or 0 if it is not one.
function parseSymbol(text, size) {
    const index = SYMBOLS.indexOf(text.toUpperCase());
    return index >= 0 && index < size ? index + 1 : 0;
}

// The region of each cell: a jigsaw's, or the boxes. `rules` are the recognizer's (recognizer/src/solver.ts).
function regionsOf(rules, size) {
    const [boxRows, boxCols] = BOXES[size];
    return rules.regions || Array.from({ length: size }, (_, r) => Array.from({ length: size }, (_, c) =>
        Math.floor(r / boxRows) * boxRows + Math.floor(c / boxCols)));
}

// Cell classes that draw the thicker lines between regions.
function boxClasses(cell, row, col, regions) {
    const last = regions.length - 1;
    if (col < last && regions[row][col] !== regions[row][col + 1]) cell.classList.add('box-right');
    if (row < last && regions[row][col] !== regions[row + 1][col]) cell.classList.add('box-bottom');
}

// The outline of a cage as an SVG path, in cells: a little inside its cells, clear of its neighbours'.
function cagePath(cells) {
    const inset = 0.08;
    const has = (row, col) => cells.some(([r, c]) => r === row && c === col);
    let path = '';
    for (const [row, col] of cells) {
        for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
            if (has(row + dr, col + dc)) continue;
            // An outer corner stops short, an inner one runs on to the neighbour's line.
            const [start, end] = [-1, 1].map((along) => {
                const [r, c] = dr ? [row, col + along] : [row + along, col];
                const off = !has(r, c) ? inset : has(r + dr, c + dc) ? -inset : 0;
                return (dr ? col : row) + (along < 0 ? off : 1 - off);
            });
            const across = (dr ? row : col) + 0.5 + (dr + dc) * (0.5 - inset);
            path += dr ? `M${start} ${across}H${end}` : `M${across} ${start}V${end}`;
        }
    }
    return path;
}

// The cell that shows a cage's sum: the first in reading order.
const sumCell = (cage) => cage.cells.reduce((a, b) => (b[0] < a[0] || (b[0] === a[0] && b[1] < a[1]) ? b : a));

function layoutGrid(container, size) {
    container.innerHTML = '';
    container.style.gridTemplateColumns = `repeat(${size}, minmax(0, 1fr))`;
    container.dataset.size = size;
}

// Draws the cages over the cells of a grid; `sumElement` makes what shows a cage's sum.
function drawCages(container, cages, size, sumElement) {
    container.classList.toggle('with-cages', Boolean(cages && cages.length));
    if (!cages || !cages.length) return;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'cages');
    svg.setAttribute('viewBox', `0 0 ${size} ${size}`);
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', cages.map((cage) => cagePath(cage.cells)).join(''));
    svg.appendChild(path);
    container.appendChild(svg);
    cages.forEach((cage, index) => {
        const [row, col] = sumCell(cage);
        const sum = sumElement(cage, index, row, col);
        sum.classList.add('cage-sum');
        sum.style.left = `${100 * col / size}%`;
        sum.style.top = `${100 * row / size}%`;
        container.appendChild(sum);
    });
}

class SudokuSolver {
    constructor() {
        this.uploadArea = document.getElementById('uploadArea');
        this.fileInput = document.getElementById('fileInput');
        this.previewSection = document.getElementById('previewSection');
        this.originalImage = document.getElementById('originalImage');
        this.detectedCard = document.getElementById('detectedCard');
        this.detectedImage = document.getElementById('detectedImage');
        this.solveButton = document.getElementById('solveButton');
        this.resolveButton = document.getElementById('resolveButton');
        this.resultsSection = document.getElementById('resultsSection');
        this.messageSection = document.getElementById('messageSection');
        this.stats = document.getElementById('stats');
        this.manualButton = document.getElementById('manualButton');
        this.shareButton = document.getElementById('shareButton');
        this.sizeChoice = document.getElementById('sizeChoice');
        this.puzzleTitle = document.getElementById('puzzleTitle');
        this.puzzleHint = document.getElementById('puzzleHint');
        this.selectedFile = null;
        this.token = null;           // authorizes feedback on the current reading
        this.recordPromise = null;   // in-flight /api/v1/readings upload
        this.rules = {};             // cages and regions of the puzzle shown; {} for a classic one
        this.recognizedRules = {};   // as recognized; null: a variant whose rules could not be made out
        this.manual = false;         // the puzzle was typed in, not recognized
        this.solution = null;        // { givens, solved } of the last solution shown
        this.size = 9;               // cells per side of the puzzle shown
        this.worker = null;          // browser recognizer module worker
        this.workerFailed = false;
        this.workerNextId = 1;
        this.workerPending = new Map();

        this.init();
    }

    init() {
        this.uploadArea.addEventListener('click', () => this.fileInput.click());
        this.fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                this.handleFileSelect(e.target.files[0]);
            }
        });
        this.uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            this.uploadArea.classList.add('dragover');
        });
        this.uploadArea.addEventListener('dragleave', () => {
            this.uploadArea.classList.remove('dragover');
        });
        this.uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            this.uploadArea.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                this.handleFileSelect(e.dataTransfer.files[0]);
            }
        });

        this.solveButton.addEventListener('click', () => this.solvePuzzle());
        this.resolveButton.addEventListener('click', () => this.solveCorrected());
        this.manualButton.addEventListener('click', () => this.startManual());
        // The focus stays on the choice, so that the arrow keys can go on through the sizes.
        this.sizeChoice.addEventListener('change', (e) => this.startManual(Number(e.target.value), false));
        this.shareButton.addEventListener('click', () => this.shareSolution());
        this.loadStats();

        if ('serviceWorker' in navigator) {
            navigator.serviceWorker.register(SITE.prefix + '/sw.js').catch(() => {});
        }
        if (new URLSearchParams(location.search).has('shared')) {
            history.replaceState(null, '', location.pathname);
            this.loadSharedImage();
        } else if (location.hash === '#manual') {
            this.startManual();
        }
    }

    // An image shared to the installed app, left in the cache by sw.js.
    async loadSharedImage() {
        try {
            const cache = await caches.open('shared-image');
            const response = await cache.match('/shared-image');
            if (!response) return;
            await cache.delete('/shared-image');
            const blob = await response.blob();
            const type = blob.type || 'image/png';
            this.handleFileSelect(new File([blob], 'shared.' + type.split('/')[1], { type }));
        } catch {
            // the upload area still works
        }
    }

    startManual(size = 9, focusGrid = true) {
        this.manual = true;
        this.token = null;
        this.selectedFile = null;
        this.clearMessages();
        this.previewSection.style.display = 'none';
        this.size = size;
        this.rules = {};
        this.setPuzzleMode();
        this.displayEditableGrid(Array.from({ length: size }, () => Array(size).fill(0)));
        this.displayGrid(null, 'solvedGrid');
        this.resolveButton.disabled = false;
        this.resultsSection.style.display = 'block';
        if (!focusGrid) return;
        this.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        this.focusCell(0);
    }

    setPuzzleMode() {
        this.puzzleTitle.textContent = t(this.manual ? 'manualTitle' : 'recognizedTitle');
        const manualHint = this.size === 16 ? 'manualHint16' : 'manualHint';
        const recognizedHint = this.rules.cages ? 'recognizedHintCages' : 'recognizedHint';
        this.puzzleHint.textContent = t(this.manual ? manualHint : recognizedHint);
        this.sizeChoice.hidden = !this.manual;
        this.sizeChoice.querySelector(`[value="${this.size}"]`).checked = true;
        this.resolveButton.textContent = t(this.manual ? 'manualSolve' : this.recognizedRules ? 'resolve' : 'solveClassic');
        this.shareButton.hidden = true;
        this.solution = null;
    }

    async loadStats() {
        try {
            const data = await (await fetch(SITE.api + '/api/v1/stats')).json();
            if (data.total > 0) {
                this.stats.textContent = t('stats', data);
                this.stats.hidden = false;
            }
        } catch {
            // stats are informational only
        }
    }

    handleFileSelect(file) {
        if (!file.type.startsWith('image/')) {
            this.showMessage(t('notImage'), 'error');
            return;
        }
        if (file.size > 10 * 1024 * 1024) {
            this.showMessage(t('tooLarge'), 'error');
            return;
        }

        this.selectedFile = file;
        this.manual = false;
        this.clearMessages();

        const reader = new FileReader();
        reader.onload = (e) => {
            this.originalImage.src = e.target.result;
            this.previewSection.style.display = 'block';
            this.resultsSection.style.display = 'none';
            this.detectedCard.style.display = 'none';
            this.solvePuzzle();
        };
        reader.readAsDataURL(file);
    }

    getWorker() {
        if (this.workerFailed || typeof Worker === 'undefined') return null;
        if (!this.worker) {
            try {
                const worker = new Worker(SITE.prefix + '/static/recognizer/recognizer.js', { type: 'module' });
                worker.onmessage = ({ data }) => {
                    if (!data || data.id == null) return;
                    const pending = this.workerPending.get(data.id);
                    if (!pending) return;
                    this.workerPending.delete(data.id);
                    if (data.error) pending.reject(new Error(data.error));
                    else pending.resolve(data);
                };
                worker.onerror = () => {
                    this.workerFailed = true;
                    this.worker = null;
                    for (const pending of this.workerPending.values()) {
                        pending.reject(new Error('Browser recognizer failed to load'));
                    }
                    this.workerPending.clear();
                };
                this.worker = worker;
            } catch {
                this.workerFailed = true;
                return null;
            }
        }
        return this.worker;
    }

    callWorker(payload) {
        const worker = this.getWorker();
        if (!worker) return Promise.reject(new Error('Browser recognizer unavailable'));
        const id = this.workerNextId++;
        return new Promise((resolve, reject) => {
            this.workerPending.set(id, { resolve, reject });
            worker.postMessage({ id, ...payload });
        });
    }

    uploadReading(file, { reading, status, width, height, ms, digitCnnVersion }) {
        const formData = new FormData();
        formData.append('image', file);
        formData.append('metadata', JSON.stringify({
            detector: reading ? reading.detector : null,
            status: reading ? status : null,
            grid: reading ? reading.digits.grid : null,
            latency_ms: Math.round(ms * 10) / 10,
            ocr_model: digitCnnVersion || null,
            width,
            height,
        }));
        return fetch(SITE.api + '/api/v1/readings', { method: 'POST', body: formData })
            .then((resp) => (resp.ok ? resp.json() : null))
            .then((data) => {
                if (data && data.token) this.token = data.token;
                this.loadStats();
            })
            .catch(() => {
                // Telemetry/upload recording is non-blocking; solving still succeeds.
            });
    }

    displayPreviewRgba(preview) {
        const canvas = document.createElement('canvas');
        canvas.width = preview.width;
        canvas.height = preview.height;
        const ctx = canvas.getContext('2d');
        ctx.putImageData(new ImageData(preview.rgba, preview.width, preview.height), 0, 0);
        this.detectedImage.src = canvas.toDataURL('image/png');
        this.detectedCard.style.display = 'block';
    }

    async solvePuzzle() {
        if (!this.selectedFile) {
            this.showMessage(t('noImage'), 'error');
            return;
        }

        this.setLoading(true);
        this.clearMessages();
        this.token = null;
        this.recordPromise = null;

        try {
            let usedBrowser = false;
            if (!this.workerFailed) {
                try {
                    const reply = await this.callWorker({ file: this.selectedFile });
                    usedBrowser = true;
                    this.recordPromise = this.uploadReading(this.selectedFile, reply);

                    if (reply.preview) {
                        this.displayPreviewRgba(reply.preview);
                    }
                    if (!reply.reading || !reply.reading.digits || !reply.reading.digits.grid) {
                        this.showMessage(t('noGrid'), 'warning');
                        return;
                    }

                    await this.showReading(reply.reading.digits.grid, reply.reading.rules);
                } catch {
                    if (usedBrowser) throw new Error('Browser recognition failed');
                    // Worker assets unavailable (e.g., local FastAPI dev without recognizer/dist): fall back to server.
                }
            }

            if (!usedBrowser) {
                const formData = new FormData();
                formData.append('image', this.selectedFile);

                const recResp = await fetch(SITE.api + '/api/v1/sudoku:recognize', { method: 'POST', body: formData });
                if (!recResp.ok) {
                    const err = await recResp.json().catch(() => ({}));
                    this.showMessage(err.detail || t('uploadFailed', { status: recResp.status }), 'error');
                    return;
                }
                const recData = await recResp.json();
                this.token = recData.token;

                if (recData.detected_image) {
                    this.displayDetectedGrid(recData.detected_image);
                }
                if (!recData.success || !recData.grid) {
                    this.showMessage(t('noGrid'), 'warning');
                    return;
                }

                await this.showReading(recData.grid, recData.rules);
            }
        } catch (error) {
            this.showMessage(t('network', { error: error.message }), 'error');
        } finally {
            this.setLoading(false);
            this.loadStats();
        }
    }

    // Shows a recognized puzzle and solves it. `rules` are null for a variant whose rules
    // could not be made out: by a classic Sudoku's it would get a wrong solution.
    async showReading(grid, rules = {}) {
        this.recognizedRules = rules;
        this.rules = rules || {};
        this.size = grid.length;
        this.setPuzzleMode();
        this.displayEditableGrid(grid);
        this.displayGrid(null, 'solvedGrid');
        this.resultsSection.style.display = 'block';
        if (rules) {
            await this.solve(grid, t('solved'));
        } else {
            this.resolveButton.disabled = false;
            this.showMessage(t('unsupported'), 'warning');
        }
    }

    async solveCorrected() {
        const grid = this.readEditableGrid();
        this.rules = this.readRules();
        if (!grid) {
            this.showMessage(t(this.size === 16 ? 'symbolsOnly16' : 'digitsOnly', { max: this.size }), 'error');
            return;
        }
        if (this.manual && this.size === 9 && grid.flat().filter(Boolean).length < 17) {
            this.showMessage(t('tooFewGivens'), 'warning');
            return;
        }
        // The rules go along only if they are not the recognized ones; {} says that it is a classic Sudoku.
        const changedRules = JSON.stringify(this.rules) === JSON.stringify(this.recognizedRules) ? undefined : this.rules;
        const sendFeedback = async () => {
            if (!this.token && this.recordPromise) {
                await this.recordPromise;
            }
            if (!this.token) return;
            await fetch(SITE.api + '/api/v1/sudoku:feedback', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ token: this.token, grid: { cells: grid }, rules: changedRules }),
            });
            this.loadStats();
        };
        if (this.token || this.recordPromise) {
            // The corrected givens are training data; failures here do not block solving.
            sendFeedback().catch(() => {});
        }
        await this.solve(grid, t(this.manual ? 'solved' : 'solvedCorrected'));
    }

    async solve(grid, successMessage) {
        let data = null;
        if (!this.workerFailed) {
            try {
                const reply = await this.callWorker({ solve: grid, rules: this.rules });
                data = reply.solved;
            } catch {
                // Fall back to API solver when worker is unavailable.
            }
        }
        if (!data) {
            const resp = await fetch(SITE.api + '/api/v1/sudoku:solve', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ grid: { cells: grid }, rules: this.rules }),
            });
            data = await resp.json();
        }
        this.markConflicts([]);
        if (data.success && data.solved) {
            // Several solutions: one is shown, and the cells whose value
            // differs between them are hatched (the puzzle's app may expect
            // another value there).
            const open = data.status === 'ambiguous' ? (data.undetermined || []) : [];
            if (data.status !== 'ambiguous') {
                this.showMessage(successMessage, 'success');
            } else if (data.undetermined) {
                this.showMessage(t('ambiguous', { count: open.length }), 'warning');
            } else {
                this.showMessage(t('ambiguousUnknown'), 'warning');
            }
            this.displayGrid(data.solved, 'solvedGrid', grid, open);
            this.solution = { givens: grid, solved: data.solved, rules: this.rules };
            this.shareButton.hidden = false;
        } else {
            const conflicts = data.conflicts || [], doubtful = data.doubtful || [];
            const reason = conflicts.length ? 'conflicts' : doubtful.length ? 'doubtful' : 'noSolution';
            this.showMessage(t(this.rules.cages && !doubtful.length ? reason + 'Cages' : reason), 'warning');
            this.markConflicts(conflicts, doubtful);
            this.displayGrid(null, 'solvedGrid');
            this.solution = null;
            this.shareButton.hidden = true;
        }
    }

    displayDetectedGrid(base64Image) {
        this.detectedImage.src = 'data:image/png;base64,' + base64Image;
        this.detectedCard.style.display = 'block';
    }

    displayEditableGrid(grid) {
        const size = grid.length;
        this.size = size;
        const container = document.getElementById('originalGrid');
        const regions = regionsOf(this.rules, size);
        layoutGrid(container, size);
        for (let row = 0; row < size; row++) {
            for (let col = 0; col < size; col++) {
                const input = document.createElement('input');
                input.className = 'sudoku-cell given';
                boxClasses(input, row, col, regions);
                input.inputMode = size === 16 ? 'text' : 'numeric';
                input.autocapitalize = 'characters';
                input.maxLength = 1;
                input.setAttribute('aria-label', t('cell', { row: row + 1, col: col + 1 }));
                input.value = symbol(grid[row][col]);
                input.addEventListener('focus', () => input.select());
                input.addEventListener('input', () => {
                    const value = parseSymbol(input.value.slice(-1), size);
                    input.value = symbol(value);
                    input.classList.toggle('edited', !this.manual && value !== grid[row][col]);
                    this.resolveButton.disabled = false;
                    if (input.value && this.manual) this.focusCell(row * size + col + 1);
                });
                input.addEventListener('keydown', (e) => {
                    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -size, ArrowDown: size }[e.key];
                    if (step) {
                        e.preventDefault();
                        this.focusCell(row * size + col + step);
                    } else if (e.key === 'Backspace' && !input.value) {
                        this.focusCell(row * size + col - 1);
                    } else if (e.key === 'Enter') {
                        this.solveCorrected();
                    }
                });
                container.appendChild(input);
            }
        }
        drawCages(container, this.rules.cages, size, (cage, index, row, col) => {
            const input = document.createElement('input');
            input.inputMode = 'numeric';
            input.maxLength = 2;
            input.setAttribute('aria-label', t('cageSum', { row: row + 1, col: col + 1 }));
            input.value = cage.total;
            input.addEventListener('focus', () => input.select());
            input.addEventListener('input', () => {
                input.value = input.value.replace(/\D/g, '');
                input.classList.toggle('edited', Number(input.value) !== cage.total);
                this.resolveButton.disabled = false;
            });
            input.addEventListener('keydown', (e) => {
                if (e.key !== 'Enter') return;
                input.select();
                this.solveCorrected();
            });
            return input;
        });
        this.resolveButton.disabled = true;
    }

    // The rules with the sums as they are now; a cage whose sum was cleared is none.
    readRules() {
        if (!this.rules.cages) return this.rules;
        const sums = document.querySelectorAll('#originalGrid .cage-sum');
        const cages = this.rules.cages
            .map((cage, index) => ({ ...cage, total: Number(sums[index].value) }))
            .filter((cage) => cage.total);
        return { ...this.rules, cages };
    }

    // Givens that repeat in a row, column, region or cage, and sums that no digits
    // reach. They stay as read: a misread or a player's mistake, only the uploader can tell.
    markConflicts(cells, cages = []) {
        const conflicting = new Set(cells.map(([row, col]) => row * this.size + col));
        this.cellInputs().forEach((input, index) => {
            input.classList.toggle('conflict', conflicting.has(index));
        });
        document.querySelectorAll('#originalGrid .cage-sum').forEach((input, index) => {
            input.classList.toggle('conflict', cages.includes(index));
        });
    }

    cellInputs() {
        return document.querySelectorAll('#originalGrid input.sudoku-cell');
    }

    focusCell(index) {
        const inputs = this.cellInputs();
        // preventScroll: focusing a cell would otherwise scroll the grid, which clips overflow
        if (index >= 0 && index < inputs.length) inputs[index].focus({ preventScroll: true });
    }

    readEditableGrid() {
        const inputs = this.cellInputs();
        const size = this.size;
        const grid = [];
        for (let i = 0; i < size * size; i++) {
            const text = inputs[i].value;
            const value = text === '' ? 0 : parseSymbol(text, size);
            if (text !== '' && value === 0) {
                return null;
            }
            if (i % size === 0) grid.push([]);
            grid[grid.length - 1].push(value);
        }
        return grid;
    }

    displayGrid(gridData, elementId, givens = null, open = []) {
        const undetermined = new Set(open.map(([row, col]) => row * 100 + col));
        const size = gridData ? gridData.length : this.size;
        const container = document.getElementById(elementId);
        const regions = regionsOf(this.rules, size);
        layoutGrid(container, size);
        for (let row = 0; row < size; row++) {
            for (let col = 0; col < size; col++) {
                const cell = document.createElement('div');
                cell.className = 'sudoku-cell';
                boxClasses(cell, row, col, regions);
                const value = gridData ? gridData[row][col] : 0;
                if (value !== 0) {
                    cell.textContent = symbol(value);
                    cell.classList.add(givens && givens[row][col] ? 'given' : 'solved');
                }
                if (undetermined.has(row * 100 + col)) {
                    cell.classList.add('undetermined');
                    cell.title = t('undeterminedCell');
                }
                container.appendChild(cell);
            }
        }
        drawCages(container, this.rules.cages, size, (cage) => {
            const sum = document.createElement('span');
            sum.textContent = cage.total;
            return sum;
        });
    }

    // The solution as an image, shared through the system share sheet where
    // the browser supports sharing files, downloaded otherwise.
    async shareSolution() {
        if (!this.solution) return;
        const blob = await new Promise((resolve) => this.drawSolution().toBlob(resolve, 'image/png'));
        const file = new File([blob], t('shareFile'), { type: 'image/png' });
        const url = location.origin + location.pathname;
        if (navigator.canShare && navigator.canShare({ files: [file] })) {
            try {
                await navigator.share({ files: [file], text: t('shareText') + ' ' + url });
            } catch {
                // cancelled
            }
            return;
        }
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = file.name;
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }

    drawSolution() {
        const { givens, solved, rules } = this.solution;
        const size = solved.length, regions = regionsOf(rules, size);
        const pad = 60, top = 140, side = 900, cell = side / size;
        const canvas = document.createElement('canvas');
        canvas.width = side + pad * 2;
        canvas.height = top + side + 130;
        const ctx = canvas.getContext('2d');
        const font = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
        ctx.fillStyle = '#f8fafc';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = '#1e293b';
        ctx.font = `700 56px ${font}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(t('brand'), canvas.width / 2, top / 2 + 10);
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(pad, top, side, side);
        for (let row = 0; row < size; row++) {
            for (let col = 0; col < size; col++) {
                const x = pad + col * cell, y = top + row * cell;
                if (givens[row][col]) {
                    ctx.fillStyle = '#f1f5f9';
                    ctx.fillRect(x, y, cell, cell);
                }
                ctx.fillStyle = givens[row][col] ? '#1e293b' : '#3b82f6';
                ctx.font = `${givens[row][col] ? 700 : 500} ${Math.round(cell * 0.6)}px ${font}`;
                ctx.fillText(symbol(solved[row][col]), x + cell / 2, y + cell / 2 + 3);
            }
        }
        ctx.lineCap = 'square';  // the pieces of a thick line meet at its corners
        const line = (x0, y0, x1, y1, thick) => {
            ctx.strokeStyle = thick ? '#334155' : '#94a3b8';
            ctx.lineWidth = thick ? 6 : 2;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
        };
        for (const thick of [false, true]) {
            for (let i = 0; i <= size; i++) {
                for (let k = 0; k < size; k++) {
                    const at = i * cell, from = k * cell, to = from + cell, edge = i === 0 || i === size;
                    if ((edge || regions[k][i - 1] !== regions[k][i]) === thick) line(pad + at, top + from, pad + at, top + to, thick);
                    if ((edge || regions[i - 1][k] !== regions[i][k]) === thick) line(pad + from, top + at, pad + to, top + at, thick);
                }
            }
        }
        for (const cage of rules.cages || []) {
            ctx.save();
            ctx.translate(pad, top);
            ctx.scale(cell, cell);
            ctx.lineWidth = 2.5 / cell;
            ctx.setLineDash([0.09, 0.06]);
            ctx.strokeStyle = '#64748b';
            ctx.stroke(new Path2D(cagePath(cage.cells)));
            ctx.restore();
            const [row, col] = sumCell(cage);
            ctx.font = `600 ${Math.round(cell * 0.22)}px ${font}`;
            ctx.textAlign = 'left';
            const x = pad + (col + 0.05) * cell, y = top + (row + 0.17) * cell;
            ctx.fillStyle = givens[row][col] ? '#f1f5f9' : '#ffffff';
            ctx.fillRect(x - 1, y - cell * 0.13, ctx.measureText(cage.total).width + 5, cell * 0.25);
            ctx.fillStyle = '#334155';
            ctx.fillText(cage.total, x + 2, y);
            ctx.textAlign = 'center';
        }
        ctx.fillStyle = '#64748b';
        ctx.font = `500 40px ${font}`;
        ctx.fillText(location.host + location.pathname.replace(/\/$/, ''), canvas.width / 2, top + side + 65);
        return canvas;
    }

    setLoading(loading) {
        const btnText = this.solveButton.querySelector('.btn-text');
        const btnLoader = this.solveButton.querySelector('.btn-loader');
        this.solveButton.disabled = loading;
        btnText.style.display = loading ? 'none' : 'inline';
        btnLoader.style.display = loading ? 'inline-flex' : 'none';
    }

    showMessage(message, type = 'info') {
        this.clearMessages();
        const messageEl = document.createElement('div');
        messageEl.className = `message message-${type}`;
        messageEl.textContent = message;
        this.messageSection.appendChild(messageEl);
    }

    clearMessages() {
        this.messageSection.innerHTML = '';
    }
}

document.addEventListener('DOMContentLoaded', () => {
    new SudokuSolver();
});
