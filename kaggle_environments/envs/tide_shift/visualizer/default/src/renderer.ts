import { getStepData, type RendererOptions } from '@kaggle-environments/core';
import algaeUrl from './assets/sprites/algae.png';
import calciumUrl from './assets/sprites/calcium.png';
import coralBleachedUrl from './assets/sprites/coral_bleached.png';
import coralOrangeUrl from './assets/sprites/coral_orange.png';
import coralPurpleUrl from './assets/sprites/coral_purple.png';
import crabOrangeUrl from './assets/sprites/crab_orange.png';
import crabPurpleUrl from './assets/sprites/crab_purple.png';
import nurseryCentralActiveUrl from './assets/sprites/nursery_central_active.png';
import nurseryCentralDormantUrl from './assets/sprites/nursery_central_dormant.png';
import nurseryHomeOrangeUrl from './assets/sprites/nursery_home_orange.png';
import nurseryHomePurpleUrl from './assets/sprites/nursery_home_purple.png';
import parrotfishOrangeUrl from './assets/sprites/parrotfish_orange.png';
import parrotfishPurpleUrl from './assets/sprites/parrotfish_purple.png';
import wrasseOrangeUrl from './assets/sprites/wrasse_orange.png';
import wrassePurpleUrl from './assets/sprites/wrasse_purple.png';

interface Cargo {
  calcium: number;
  algae: number;
  bio_cement: number;
}

interface UnitState {
  type: 'PARROTFISH' | 'CRAB' | 'WRASSE' | string;
  pos: [number, number];
  cargo: Cargo;
  move_cooldown: number;
  nursery_idle_turns: number;
  docked_nursery: string | null;
}

interface PlayerState {
  score: number;
  units_built: number;
  build_reserve: number;
  claimed_bridges: [string, string][];
  units: Record<string, UnitState>;
}

interface NurserySlot {
  owner: number;
  calcium: number;
  algae: number;
  turns_left: number;
  expires_in: number;
}

interface NurseryOutput {
  owner: number | null;
  unlocks_in: number;
}

interface NurseryState {
  id: string;
  pos: [number, number];
  kind: 'HOME' | 'CENTRAL' | string;
  owner: number | null;
  slots: NurserySlot[];
  outputs: NurseryOutput[];
  batches_left: number;
  dormant_turns: number;
  docked_players: number[];
}

interface Fragment {
  pos: [number, number];
  kind: 'CALCIUM' | 'ALGAE' | string;
  count: number;
}

interface Stash {
  pos: [number, number];
  calcium: number;
  algae: number;
  bio_cement: number;
}

interface TideShiftObservation {
  step: number;
  player: number;
  tide?: { phase: number; turns_to_flip: number };
  board?: {
    size: number;
    tiles: number[][];
    currents: string[][];
    fragments: Fragment[];
    stashes: Stash[];
  };
  nurseries?: NurseryState[];
  players?: PlayerState[];
}

interface ShellRefs {
  root: HTMLDivElement;
  stage: HTMLDivElement;
  metaPanel: HTMLElement;
  mobileBar: HTMLElement;
  mScores: [HTMLSpanElement, HTMLSpanElement];
  isDialogOpen: () => boolean;
  closeDialog: () => void;
  pCards: [HTMLDivElement, HTMLDivElement];
  pNames: [HTMLSpanElement, HTMLSpanElement];
  pScores: [HTMLSpanElement, HTMLSpanElement];
  pDeltas: [HTMLSpanElement, HTMLSpanElement];
  pMeta: [HTMLDivElement, HTMLDivElement];
  boardWrap: HTMLDivElement;
  canvas: HTMLCanvasElement;
  nurseryStrip: HTMLDivElement;
  statusMain: HTMLDivElement;
  tideCountdown: HTMLDivElement;
}

const TEAM_COLORS = ['#5e34b2', '#d95e18'] as const;
const TEAM_CORAL_FILL = ['#bfa9f5', '#fbb882'] as const;
const TEAM_CORAL_STROKE = ['#6747b8', '#c95319'] as const;
const BOARD_WATER_FILL = '#d9effa';
const BOARD_GRID_STROKE = '#bcdbec';
const FORFEIT_STATUSES = new Set(['ERROR', 'INVALID', 'TIMEOUT']);
const FORFEIT_TEXT: Record<string, string> = {
  TIMEOUT: 'timed out',
  INVALID: 'submitted an invalid action',
  ERROR: 'errored',
};

const shellCache = new WeakMap<HTMLElement, ShellRefs>();

// Canvas renders synchronously before bundled data-URI PNGs decode, so redraw once ready.
const pendingSpriteRedraws = new Map<HTMLElement, RendererOptions>();
let spritesReady = false;
const ALL_SPRITES: HTMLImageElement[] = [];

function loadSprite(url: string): HTMLImageElement {
  const img = new Image();
  ALL_SPRITES.push(img);
  img.onload = () => {
    if (!spritesReady && ALL_SPRITES.every((s) => s.complete && s.naturalWidth > 0)) {
      spritesReady = true;
      const queued = Array.from(pendingSpriteRedraws.entries());
      pendingSpriteRedraws.clear();
      for (const [parent, opts] of queued) {
        if (parent.isConnected) renderer(opts);
      }
    }
  };
  img.src = url;
  return img;
}

const CORAL_SHEETS: Record<number, HTMLImageElement> = {
  1: loadSprite(coralBleachedUrl),
  2: loadSprite(coralPurpleUrl),
  3: loadSprite(coralOrangeUrl),
};

const FRAGMENT_SPRITES: Record<string, HTMLImageElement> = {
  CALCIUM: loadSprite(calciumUrl),
  ALGAE: loadSprite(algaeUrl),
};

const UNIT_SPRITES: Record<string, readonly [HTMLImageElement, HTMLImageElement]> = {
  PARROTFISH: [loadSprite(parrotfishPurpleUrl), loadSprite(parrotfishOrangeUrl)],
  CRAB: [loadSprite(crabPurpleUrl), loadSprite(crabOrangeUrl)],
  WRASSE: [loadSprite(wrassePurpleUrl), loadSprite(wrasseOrangeUrl)],
};

const NURSERY_SPRITES = {
  home: [loadSprite(nurseryHomePurpleUrl), loadSprite(nurseryHomeOrangeUrl)] as const,
  centralActive: loadSprite(nurseryCentralActiveUrl),
  centralDormant: loadSprite(nurseryCentralDormantUrl),
};

function isCoralTile(tiles: number[][], size: number, x: number, y: number): boolean {
  if (x < 0 || y < 0 || x >= size || y >= size) return false;
  const t = tiles[y]?.[x];
  return t === 1 || t === 2 || t === 3;
}

function coralQuadrantTileIndex(vert: boolean, horiz: boolean, diag: boolean): number {
  if (!vert && !horiz) return 0;
  if (!vert && horiz) return 1;
  if (vert && !horiz) return 2;
  return diag ? 4 : 3;
}

function drawCoralTile(
  ctx: CanvasRenderingContext2D,
  sheet: HTMLImageElement,
  tiles: number[][],
  size: number,
  x: number,
  y: number,
  cell: number,
  dpr: number
): void {
  const snap = (v: number) => Math.round(v * dpr) / dpr;
  const x0 = snap(x * cell);
  const xm = snap((x + 0.5) * cell);
  const x1 = snap((x + 1) * cell);
  const y0 = snap(y * cell);
  const ym = snap((y + 0.5) * cell);
  const y1 = snap((y + 1) * cell);

  const srcTile = sheet.naturalWidth / 5;
  const srcHalf = srcTile / 2;
  const srcH = sheet.naturalHeight;
  const srcHalfH = srcH / 2;

  const n = isCoralTile(tiles, size, x, y - 1);
  const s = isCoralTile(tiles, size, x, y + 1);
  const w = isCoralTile(tiles, size, x - 1, y);
  const e = isCoralTile(tiles, size, x + 1, y);

  const tl = coralQuadrantTileIndex(n, w, isCoralTile(tiles, size, x - 1, y - 1));
  const tr = coralQuadrantTileIndex(n, e, isCoralTile(tiles, size, x + 1, y - 1));
  const bl = coralQuadrantTileIndex(s, w, isCoralTile(tiles, size, x - 1, y + 1));
  const br = coralQuadrantTileIndex(s, e, isCoralTile(tiles, size, x + 1, y + 1));

  ctx.drawImage(sheet, tl * srcTile, 0, srcHalf, srcHalfH, x0, y0, xm - x0, ym - y0);
  ctx.drawImage(sheet, tr * srcTile + srcHalf, 0, srcHalf, srcHalfH, xm, y0, x1 - xm, ym - y0);
  ctx.drawImage(sheet, bl * srcTile, srcHalfH, srcHalf, srcHalfH, x0, ym, xm - x0, y1 - ym);
  ctx.drawImage(sheet, br * srcTile + srcHalf, srcHalfH, srcHalf, srcHalfH, xm, ym, x1 - xm, y1 - ym);
}

function buildShell(parent: HTMLElement): ShellRefs {
  parent.textContent = '';

  const root = document.createElement('div');
  root.className = 'renderer-container';

  const stage = document.createElement('div');
  stage.className = 'stage';

  const metaPanel = document.createElement('aside');
  metaPanel.className = 'meta-panel sketched-border';

  const panelTitle = document.createElement('h1');
  panelTitle.className = 'panel-title';
  panelTitle.textContent = 'Tide Shift';

  const playersGroup = document.createElement('div');
  playersGroup.className = 'players-group';

  const makePlayerCard = (idx: 0 | 1) => {
    const card = document.createElement('div');
    card.className = `player-card sketched-border p${idx}`;
    const top = document.createElement('div');
    top.className = 'player-top';
    const name = document.createElement('span');
    name.className = 'player-name';
    const scoreWrap = document.createElement('span');
    const score = document.createElement('span');
    score.className = 'player-score';
    const delta = document.createElement('span');
    delta.className = 'score-delta';
    scoreWrap.append(score, delta);
    top.append(name, scoreWrap);
    const meta = document.createElement('div');
    meta.className = 'player-meta';
    card.append(top, meta);
    return { card, name, score, delta, meta };
  };

  const p0 = makePlayerCard(0);
  const p1 = makePlayerCard(1);
  playersGroup.append(p0.card, p1.card);

  const status = document.createElement('div');
  status.className = 'status-container sketched-border';
  const statusMain = document.createElement('div');
  statusMain.className = 'status-main';
  const tideCountdown = document.createElement('div');
  tideCountdown.className = 'tide-countdown';
  status.append(statusMain, tideCountdown);

  const nurserySection = document.createElement('div');
  nurserySection.className = 'panel-section';
  const nurseryHeading = document.createElement('div');
  nurseryHeading.className = 'section-label';
  nurseryHeading.textContent = 'Nurseries';
  const nurseryStrip = document.createElement('div');
  nurseryStrip.className = 'nursery-strip';
  nurserySection.append(nurseryHeading, nurseryStrip);

  const legend = document.createElement('div');
  legend.className = 'legend-bar';

  const makeLegendRow = (label: string, items: HTMLElement[], extraClass = '') => {
    const row = document.createElement('div');
    row.className = extraClass ? `legend-row ${extraClass}` : 'legend-row';
    const key = document.createElement('span');
    key.className = 'legend-key';
    key.textContent = `${label}:`;
    const val = document.createElement('div');
    val.className = 'legend-items';
    val.append(...items);
    row.append(key, val);
    return row;
  };

  const makeLegendItem = (markers: Node[], text: string) => {
    const item = document.createElement('span');
    item.className = 'legend-item';
    item.append(...markers, text);
    return item;
  };

  const makeSpriteMarker = (url: string, extraClass = '') => {
    const img = document.createElement('img');
    img.src = url;
    img.alt = '';
    img.className = extraClass ? `legend-sprite ${extraClass}` : 'legend-sprite';
    return img;
  };

  const makeSwatch = (className: string) => {
    const el = document.createElement('span');
    el.className = className;
    el.setAttribute('aria-hidden', 'true');
    return el;
  };

  const makeCurrentMarker = () => {
    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('viewBox', '0 0 24 14');
    svg.setAttribute('aria-hidden', 'true');
    svg.classList.add('legend-current');

    const bg = document.createElementNS(svgNS, 'rect');
    bg.setAttribute('x', '0.5');
    bg.setAttribute('y', '0.5');
    bg.setAttribute('width', '23');
    bg.setAttribute('height', '13');
    bg.setAttribute('rx', '6.5');
    bg.setAttribute('fill', 'rgba(172, 222, 246, 0.92)');
    svg.appendChild(bg);

    for (const [color, width, dy] of [
      ['rgba(74, 146, 188, 0.78)', '2.2', '0.6'],
      ['#ffffff', '1.4', '0'],
    ] as const) {
      const wave = document.createElementNS(svgNS, 'path');
      wave.setAttribute('d', 'M 3.5 7 Q 6.8 3.8, 10 7 T 16.5 7');
      wave.setAttribute('fill', 'none');
      wave.setAttribute('stroke', color);
      wave.setAttribute('stroke-width', width);
      wave.setAttribute('stroke-linecap', 'round');
      if (dy !== '0') wave.setAttribute('transform', `translate(0 ${dy})`);
      svg.appendChild(wave);

      const head = document.createElementNS(svgNS, 'path');
      head.setAttribute('d', 'M 15.2 4.3 L 20.5 7 L 15.2 9.7 Z');
      head.setAttribute('fill', color);
      if (dy !== '0') head.setAttribute('transform', `translate(0 ${dy})`);
      svg.appendChild(head);
    }
    return svg;
  };

  legend.append(
    makeLegendRow(
      'Units',
      [
        makeLegendItem([makeSpriteMarker(parrotfishPurpleUrl, 'unit')], 'Parrotfish'),
        makeLegendItem([makeSpriteMarker(crabPurpleUrl, 'unit')], 'Crab'),
        makeLegendItem([makeSpriteMarker(wrassePurpleUrl, 'unit')], 'Wrasse'),
      ],
      'legend-units'
    ),
    makeLegendRow('Cargo', [
      makeLegendItem([makeSpriteMarker(calciumUrl), makeSwatch('legend-pip calcium')], 'Calcium'),
      makeLegendItem([makeSpriteMarker(algaeUrl), makeSwatch('legend-pip algae')], 'Algae'),
      makeLegendItem([makeSwatch('legend-pip biocement')], 'Bio-cement'),
    ]),
    makeLegendRow('Status', [
      makeLegendItem([makeSwatch('legend-status cooldown')], 'Cooldown'),
      makeLegendItem([makeSwatch('legend-status docked')], 'Docked'),
      makeLegendItem([makeSwatch('legend-status restored')], 'Restored'),
    ]),
    makeLegendRow('Board', [
      makeLegendItem([makeCurrentMarker()], 'Current'),
      makeLegendItem([makeSwatch('legend-move')], 'Move'),
      makeLegendItem([makeSwatch('legend-dash')], 'Dash'),
    ]),
    makeLegendRow('Nurseries', [
      makeLegendItem([makeSpriteMarker(nurseryHomePurpleUrl)], 'Home'),
      makeLegendItem([makeSpriteMarker(nurseryCentralActiveUrl)], 'Active'),
      makeLegendItem([makeSpriteMarker(nurseryCentralDormantUrl)], 'Dormant'),
    ])
  );

  metaPanel.append(panelTitle, playersGroup, status, nurserySection, legend);

  const mobileBar = document.createElement('header');
  mobileBar.className = 'mobile-title-bar sketched-border';
  const mobileInfo = document.createElement('div');
  mobileInfo.className = 'mobile-title-bar-info';
  const mobileTitle = document.createElement('span');
  mobileTitle.className = 'mobile-title';
  mobileTitle.textContent = 'Tide Shift';
  const mobileScores = document.createElement('span');
  mobileScores.className = 'mobile-scores';
  const makeMobileScore = (idx: 0 | 1) => {
    const wrap = document.createElement('span');
    wrap.className = 'mobile-score-item';
    const dot = document.createElement('span');
    dot.className = `mobile-score-dot p${idx}`;
    dot.setAttribute('aria-hidden', 'true');
    const val = document.createElement('span');
    val.className = 'mobile-score-val';
    wrap.append(dot, val);
    return { wrap, val };
  };
  const ms0 = makeMobileScore(0);
  const ms1 = makeMobileScore(1);
  const scoreSep = document.createElement('span');
  scoreSep.className = 'mobile-score-sep';
  scoreSep.textContent = '–';
  mobileScores.append(ms0.wrap, scoreSep, ms1.wrap);
  mobileInfo.append(mobileTitle, mobileScores);

  const mobileToggles = document.createElement('div');
  mobileToggles.className = 'mobile-title-bar-toggles';
  const infoToggle = document.createElement('button');
  infoToggle.type = 'button';
  infoToggle.className = 'header-toggle';
  infoToggle.textContent = 'Info';
  infoToggle.setAttribute('aria-expanded', 'false');
  mobileToggles.appendChild(infoToggle);
  mobileBar.append(mobileInfo, mobileToggles);

  const boardWrap = document.createElement('div');
  boardWrap.className = 'board-wrap';
  const canvas = document.createElement('canvas');
  boardWrap.appendChild(canvas);

  stage.append(mobileBar, metaPanel, boardWrap);

  const dialog = document.createElement('div');
  dialog.className = 'simple-dialog';
  dialog.hidden = true;
  const dialogTitlebar = document.createElement('div');
  dialogTitlebar.className = 'simple-dialog-titlebar';
  const dialogTitle = document.createElement('span');
  dialogTitle.className = 'simple-dialog-title';
  dialogTitle.textContent = 'Tide Shift';
  const dialogClose = document.createElement('button');
  dialogClose.type = 'button';
  dialogClose.className = 'simple-dialog-close';
  dialogClose.setAttribute('aria-label', 'Close');
  dialogClose.textContent = '×';
  dialogTitlebar.append(dialogTitle, dialogClose);
  const dialogBody = document.createElement('div');
  dialogBody.className = 'simple-dialog-body';
  dialog.append(dialogTitlebar, dialogBody);

  let dialogOpen = false;
  const closeDialog = () => {
    if (!dialogOpen) return;
    stage.insertBefore(metaPanel, boardWrap);
    dialog.hidden = true;
    dialogOpen = false;
    infoToggle.setAttribute('aria-expanded', 'false');
  };
  const openDialog = () => {
    if (dialogOpen) {
      closeDialog();
      return;
    }
    dialogBody.appendChild(metaPanel);
    dialog.hidden = false;
    dialogOpen = true;
    infoToggle.setAttribute('aria-expanded', 'true');
    dialogClose.focus();
  };

  infoToggle.addEventListener('click', (e) => {
    e.preventDefault();
    openDialog();
  });
  dialogClose.addEventListener('click', (e) => {
    e.preventDefault();
    closeDialog();
  });
  dialog.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      closeDialog();
    }
  });

  root.append(stage, dialog);
  parent.appendChild(root);

  return {
    root,
    stage,
    metaPanel,
    mobileBar,
    mScores: [ms0.val, ms1.val],
    isDialogOpen: () => dialogOpen,
    closeDialog,
    pCards: [p0.card, p1.card],
    pNames: [p0.name, p1.name],
    pScores: [p0.score, p1.score],
    pDeltas: [p0.delta, p1.delta],
    pMeta: [p0.meta, p1.meta],
    boardWrap,
    canvas,
    nurseryStrip,
    statusMain,
    tideCountdown,
  };
}

function addRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function strokeWavyArrow(
  ctx: CanvasRenderingContext2D,
  pts: readonly [number, number][],
  dx: number,
  dy: number,
  color: string,
  lineWidth: number,
  arrowSize: number,
  offsetY: number
): void {
  if (pts.length < 2) return;
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1] + offsetY);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i][0], pts[i][1] + offsetY);
  }
  ctx.stroke();

  const [ex, eyRaw] = pts[pts.length - 1];
  const ey = eyRaw + offsetY;
  const px = -dy;
  const py = dx;
  ctx.beginPath();
  ctx.moveTo(ex + dx * arrowSize * 0.45, ey + dy * arrowSize * 0.45);
  ctx.lineTo(ex - dx * arrowSize * 0.72 + px * arrowSize * 0.62, ey - dy * arrowSize * 0.72 + py * arrowSize * 0.62);
  ctx.lineTo(ex - dx * arrowSize * 0.72 - px * arrowSize * 0.62, ey - dy * arrowSize * 0.72 - py * arrowSize * 0.62);
  ctx.closePath();
  ctx.fill();
}

function drawCurrentLanes(
  ctx: CanvasRenderingContext2D,
  currents: string[][],
  tiles: number[][],
  size: number,
  cell: number
): void {
  type Run = { dir: 'N' | 'S' | 'E' | 'W'; x: number; y: number; len: number };
  const runs: Run[] = [];

  for (let y = 0; y < size; y++) {
    let x = 0;
    while (x < size) {
      const d = currents[y]?.[x];
      if ((d === 'E' || d === 'W') && tiles[y]?.[x] !== 4) {
        const sx = x;
        while (x < size && currents[y]?.[x] === d && tiles[y]?.[x] !== 4) x++;
        runs.push({ dir: d, x: sx, y, len: x - sx });
      } else {
        x++;
      }
    }
  }
  for (let x = 0; x < size; x++) {
    let y = 0;
    while (y < size) {
      const d = currents[y]?.[x];
      if ((d === 'N' || d === 'S') && tiles[y]?.[x] !== 4) {
        const sy = y;
        while (y < size && currents[y]?.[x] === d && tiles[y]?.[x] !== 4) y++;
        runs.push({ dir: d, x, y: sy, len: y - sy });
      } else {
        y++;
      }
    }
  }

  const pad = cell * 0.08;
  const radius = cell * 0.36;
  ctx.save();
  ctx.fillStyle = 'rgba(172, 222, 246, 0.8)';
  for (const run of runs) {
    const horiz = run.dir === 'E' || run.dir === 'W';
    const rx = run.x * cell + pad;
    const ry = run.y * cell + pad;
    const rw = (horiz ? run.len : 1) * cell - pad * 2;
    const rh = (horiz ? 1 : run.len) * cell - pad * 2;
    addRoundedRectPath(ctx, rx, ry, rw, rh, radius);
    ctx.fill();
  }

  const lineW = Math.max(1.2, cell * 0.095);
  const arrowSz = cell * 0.25;
  const amp = cell * 0.13;
  const shadowDy = Math.max(0.75, cell * 0.035);

  for (const run of runs) {
    const horiz = run.dir === 'E' || run.dir === 'W';
    const sgn = run.dir === 'E' || run.dir === 'S' ? 1 : -1;
    const dx = horiz ? sgn : 0;
    const dy = horiz ? 0 : sgn;
    const count = Math.max(1, Math.round(run.len / 2));
    const slot = run.len / count;
    const margin = Math.min(0.2, slot * 0.16);

    for (let k = 0; k < count; k++) {
      const tStart = k * slot + margin;
      const tEnd = (k + 1) * slot - margin * 1.1;
      if (tEnd <= tStart) continue;
      const steps = Math.max(8, Math.round((tEnd - tStart) * 14));
      const pts: [number, number][] = [];
      for (let i = 0; i <= steps; i++) {
        const u = tStart + ((tEnd - tStart) * i) / steps;
        const pos = sgn > 0 ? u : run.len - u;
        const wave = Math.sin(((u - tStart) / (tEnd - tStart)) * Math.PI * 2) * amp;
        pts.push(
          horiz
            ? [(run.x + pos) * cell, (run.y + 0.5) * cell + wave]
            : [(run.x + 0.5) * cell + wave, (run.y + pos) * cell]
        );
      }
      strokeWavyArrow(ctx, pts, dx, dy, 'rgba(74, 146, 188, 0.72)', lineW + 1, arrowSz * 1.08, shadowDy);
      strokeWavyArrow(ctx, pts, dx, dy, 'rgba(255, 255, 255, 0.96)', lineW, arrowSz, 0);
    }
  }
  ctx.restore();
}

function drawCoralCurrentChevron(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  cell: number,
  dir: string
): void {
  const angles: Record<string, number> = { E: 0, S: Math.PI / 2, W: Math.PI, N: -Math.PI / 2 };
  const angle = angles[dir];
  if (angle === undefined) return;
  const r = cell * 0.22;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(-r * 0.75, -r * 0.75);
  ctx.lineTo(r * 0.65, 0);
  ctx.lineTo(-r * 0.75, r * 0.75);
  ctx.strokeStyle = 'rgba(34, 68, 92, 0.75)';
  ctx.lineWidth = Math.max(2.4, cell * 0.14);
  ctx.stroke();
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
  ctx.lineWidth = Math.max(1.2, cell * 0.08);
  ctx.stroke();
  ctx.restore();
}

function drawNursery(ctx: CanvasRenderingContext2D, nursery: NurseryState, x: number, y: number, cell: number): void {
  const pad = Math.max(1, cell * 0.06);
  const isDormant = nursery.dormant_turns > 0;
  const isHome = nursery.kind === 'HOME';
  const sprite = isHome
    ? NURSERY_SPRITES.home[nursery.owner === 1 ? 1 : 0]
    : isDormant
      ? NURSERY_SPRITES.centralDormant
      : NURSERY_SPRITES.centralActive;

  if (sprite && sprite.complete && sprite.naturalWidth > 0) {
    const sz = cell * 1.12;
    ctx.drawImage(sprite, x + (cell - sz) / 2, y + (cell - sz) / 2, sz, sz);
    if (!isHome) {
      const label = isDormant ? `${nursery.dormant_turns}` : `${nursery.batches_left}`;
      const tx = x + cell / 2;
      const ty = y + cell * 0.48;
      ctx.font = `700 ${Math.max(8, Math.floor(cell * 0.42))}px Inter, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.strokeStyle = isDormant ? 'rgba(24, 30, 38, 0.9)' : 'rgba(255, 252, 238, 0.92)';
      ctx.lineWidth = Math.max(2, cell * 0.11);
      ctx.lineJoin = 'round';
      ctx.strokeText(label, tx, ty);
      ctx.fillStyle = isDormant ? '#f5f8fc' : '#181e26';
      ctx.fillText(label, tx, ty);
    }
  } else {
    const borderColor =
      isHome && nursery.owner !== null ? TEAM_COLORS[nursery.owner] : isDormant ? '#7d786d' : '#262522';

    ctx.fillStyle = isDormant ? '#dad5c7' : '#ffffff';
    ctx.fillRect(x + pad, y + pad, cell - pad * 2, cell - pad * 2);

    if (isDormant) {
      ctx.strokeStyle = '#a39d8f';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x + pad, y + cell - pad);
      ctx.lineTo(x + cell - pad, y + pad);
      ctx.stroke();
    }

    ctx.strokeStyle = borderColor;
    ctx.lineWidth = Math.max(1.5, cell * 0.11);
    ctx.strokeRect(x + pad, y + pad, cell - pad * 2, cell - pad * 2);

    if (isHome) {
      const cx = x + cell / 2;
      const cy = y + cell * 0.54;
      const w = cell * 0.42;
      const h = cell * 0.32;
      ctx.fillStyle = nursery.owner !== null ? (TEAM_COLORS[nursery.owner] ?? '#262522') : '#262522';
      ctx.beginPath();
      ctx.moveTo(cx, cy - h * 0.95);
      ctx.lineTo(cx + w * 0.62, cy - h * 0.05);
      ctx.lineTo(cx + w * 0.42, cy - h * 0.05);
      ctx.lineTo(cx + w * 0.42, cy + h * 0.75);
      ctx.lineTo(cx - w * 0.42, cy + h * 0.75);
      ctx.lineTo(cx - w * 0.42, cy - h * 0.05);
      ctx.lineTo(cx - w * 0.62, cy - h * 0.05);
      ctx.closePath();
      ctx.fill();
    } else {
      const label = isDormant ? `${nursery.dormant_turns}` : `${nursery.batches_left}`;
      ctx.fillStyle = isDormant ? '#57534a' : '#111111';
      ctx.font = `700 ${Math.max(7, Math.floor(cell * 0.44))}px Inter, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, x + cell / 2, y + cell * 0.53);
    }
  }

  // Top pips: active (filled) and waiting half-slot (hollow) batches.
  const pipR = Math.max(1.5, cell * 0.1);
  nursery.slots.slice(0, 3).forEach((slot, idx) => {
    const px = x + cell * 0.25 + idx * pipR * 2.5;
    const py = y + pipR + 1;
    ctx.beginPath();
    ctx.arc(px, py, pipR, 0, Math.PI * 2);
    const col = TEAM_COLORS[slot.owner] ?? '#333';
    if (slot.turns_left > 0) {
      ctx.fillStyle = col;
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 0.8;
      ctx.stroke();
    } else {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
      ctx.fill();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }
  });

  // Bottom-right gold pips: ready bio-cement outputs (solid = locked, hollow = unlocked).
  const outSize = Math.max(2.5, cell * 0.16);
  nursery.outputs.slice(0, 4).forEach((out, idx) => {
    const ox = x + cell - pad - outSize - idx * (outSize + 1);
    const oy = y + cell - pad - outSize;
    if (out.owner !== null && out.unlocks_in > 0) {
      ctx.fillStyle = '#d4a017';
      ctx.fillRect(ox, oy, outSize, outSize);
    } else {
      ctx.strokeStyle = '#9c740c';
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, outSize, outSize);
    }
  });
}

function drawUnit(
  ctx: CanvasRenderingContext2D,
  unit: UnitState,
  player: number,
  x: number,
  y: number,
  cell: number
): void {
  const cx = x + cell / 2;
  const cy = y + cell / 2;
  const fill = TEAM_COLORS[player] ?? '#333';

  const sprite = UNIT_SPRITES[unit.type]?.[player] ?? UNIT_SPRITES.PARROTFISH[player];
  if (sprite && sprite.complete && sprite.naturalWidth > 0) {
    // Draw slightly oversize so the baked sticker rim + shadow stay readable over coral.
    const sz = cell * 1.24;
    ctx.drawImage(sprite, cx - sz / 2, cy - sz / 2, sz, sz);
    const lineW = Math.max(1.8, cell * 0.11);
    if (unit.docked_nursery) {
      const inset = lineW / 2;
      ctx.strokeStyle = '#0ea5a4';
      ctx.lineWidth = lineW;
      ctx.strokeRect(x + inset, y + inset, cell - inset * 2, cell - inset * 2);
    }
    if (unit.move_cooldown > 0) {
      const inset = unit.docked_nursery ? lineW * 1.6 : lineW / 2;
      ctx.strokeStyle = '#cc1f1f';
      ctx.lineWidth = lineW;
      ctx.strokeRect(x + inset, y + inset, cell - inset * 2, cell - inset * 2);
    }
  } else {
    if (unit.docked_nursery) {
      ctx.strokeStyle = '#0ea5a4';
      ctx.lineWidth = Math.max(1.5, cell * 0.11);
      ctx.strokeRect(x + 1, y + 1, cell - 2, cell - 2);
    }
    ctx.fillStyle = fill;
    ctx.strokeStyle = unit.move_cooldown > 0 ? '#cc1f1f' : '#111111';
    ctx.lineWidth = unit.move_cooldown > 0 ? Math.max(1.8, cell * 0.12) : Math.max(1, cell * 0.06);

    if (unit.type === 'CRAB') {
      const s = cell * 0.68;
      ctx.fillRect(cx - s / 2, cy - s / 2, s, s);
      ctx.strokeRect(cx - s / 2, cy - s / 2, s, s);
    } else if (unit.type === 'WRASSE') {
      const r = cell * 0.38;
      ctx.beginPath();
      ctx.moveTo(cx, cy - r);
      ctx.lineTo(cx + r, cy + r * 0.85);
      ctx.lineTo(cx - r, cy + r * 0.85);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.arc(cx, cy, cell * 0.34, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // Cargo pips along the top edge of the tile.
  const pips: string[] = [];
  for (let i = 0; i < (unit.cargo?.bio_cement ?? 0); i++) pips.push('#f2c94c');
  for (let i = 0; i < (unit.cargo?.calcium ?? 0); i++) pips.push('#ffffff');
  for (let i = 0; i < (unit.cargo?.algae ?? 0); i++) pips.push('#2ecc71');
  if (pips.length > 0) {
    const r = Math.max(1.5, cell * 0.1);
    const step = Math.min(r * 2.2, (cell * 0.85) / Math.max(1, pips.length));
    const startX = cx - ((pips.length - 1) * step) / 2;
    const py = y + r + 1;
    pips.forEach((col, i) => {
      ctx.beginPath();
      ctx.arc(startX + i * step, py, r, 0, Math.PI * 2);
      ctx.fillStyle = col;
      ctx.fill();
      ctx.strokeStyle = '#111111';
      ctx.lineWidth = 0.7;
      ctx.stroke();
    });
  }
}

function pluralize(count: number, singular: string, plural = `${singular}s`): string {
  return count === 1 ? `1 ${singular}` : `${count} ${plural}`;
}

function teamLabel(idx: number, names: readonly [string, string]): string {
  return names[idx] || `Player ${idx + 1}`;
}

function formatNurseryName(nursery: NurseryState, names: readonly [string, string]): string {
  if (nursery.kind === 'HOME') {
    return nursery.owner !== null ? `${teamLabel(nursery.owner, names)} Home` : 'Home Nursery';
  }
  const match = /\d+$/.exec(nursery.id);
  const num = match ? Number(match[0]) + 1 : null;
  return num !== null ? `Central Nursery ${num}` : 'Central Nursery';
}

function updateNurseryStrip(
  container: HTMLDivElement,
  nurseries: NurseryState[],
  names: readonly [string, string]
): void {
  container.textContent = '';
  for (const n of nurseries) {
    const pill = document.createElement('div');
    const classes = ['nursery-pill', 'sketched-border'];
    if (n.dormant_turns > 0) classes.push('dormant');
    if (n.kind === 'HOME' && n.owner === 0) classes.push('home0');
    if (n.kind === 'HOME' && n.owner === 1) classes.push('home1');
    pill.className = classes.join(' ');

    const header = document.createElement('div');
    header.className = 'nursery-top';
    const title = document.createElement('span');
    title.className = 'nursery-name';
    title.textContent = formatNurseryName(n, names);
    const badge = document.createElement('span');
    badge.className = 'nursery-badge';
    if (n.kind !== 'HOME') {
      badge.textContent =
        n.dormant_turns > 0
          ? `Dormant (${pluralize(n.dormant_turns, 'turn')})`
          : `${pluralize(n.batches_left, 'batch', 'batches')} left`;
    }
    header.append(title, badge);

    const details: string[] = [];
    const activeSlots = n.slots.filter((s) => s.turns_left > 0);
    if (activeSlots.length > 0) {
      details.push(
        `Processing: ${activeSlots.map((s) => `${teamLabel(s.owner, names)} (${pluralize(s.turns_left, 'turn')})`).join(', ')}`
      );
    }
    const halfSlots = n.slots.filter((s) => s.turns_left < 0);
    if (halfSlots.length > 0) {
      details.push(`Waiting: ${halfSlots.length}`);
    }
    if (n.outputs.length > 0) {
      const outLocked = n.outputs.filter((o) => o.owner !== null && o.unlocks_in > 0).length;
      const outFree = n.outputs.length - outLocked;
      const outParts: string[] = [];
      if (outLocked > 0) outParts.push(`${outLocked} locked`);
      if (outFree > 0) outParts.push(`${outFree} unlocked`);
      details.push(`Ready: ${outParts.join(', ')}`);
    }
    if (n.docked_players.length > 0) {
      details.push(`Docked: ${n.docked_players.map((p) => teamLabel(p, names)).join(', ')}`);
    }

    const body = document.createElement('div');
    body.className = 'nursery-detail';
    body.textContent = details.length > 0 ? details.join(' · ') : n.dormant_turns > 0 ? 'Inactive' : 'Idle';

    pill.append(header, body);
    container.appendChild(pill);
  }
}

export function renderer(options: RendererOptions): void {
  const { parent, replay, step, agents } = options;
  if (!parent || !replay) return;

  // ReplayAdapter removes canvases on major resizes; rebuild if detached.
  let refs = shellCache.get(parent);
  if (!refs || !refs.canvas.isConnected) {
    refs = buildShell(parent);
    shellCache.set(parent, refs);
  }

  const stepData = getStepData<TideShiftObservation>(replay, step);
  if (!stepData) return;
  const obs = stepData[0]?.observation;
  const board = obs?.board;
  const players = obs?.players ?? [];
  const nurseries = obs?.nurseries ?? [];
  if (!board || players.length < 2) return;

  const prevStepData = step > 0 ? getStepData<TideShiftObservation>(replay, step - 1) : null;
  const prevObs = prevStepData?.[0]?.observation;
  const prevTiles = prevObs?.board?.tiles;
  const prevPlayers = prevObs?.players ?? [];

  const teamNames: string[] = (replay as any)?.info?.TeamNames ?? [];
  const names: [string, string] = [
    agents?.[0]?.name || teamNames[0] || 'Player 1',
    agents?.[1]?.name || teamNames[1] || 'Player 2',
  ];

  const maxUnits = Number((replay.configuration as any)?.maxUnitsPerPlayer) || 12;
  const scores: [number, number] = [players[0].score ?? 0, players[1].score ?? 0];

  for (let i = 0; i < 2; i++) {
    const pl = players[i];
    const prevScore = prevPlayers[i]?.score ?? pl.score;
    const delta = pl.score - prevScore;
    refs.pNames[i].textContent = names[i];
    refs.pScores[i].textContent = `${pl.score}`;
    refs.mScores[i].textContent = `${pl.score}`;
    refs.pDeltas[i].textContent = delta > 0 ? `+${delta}` : '';
    const uCount = Object.keys(pl.units ?? {}).length;
    refs.pMeta[i].textContent =
      `Build Reserve: ${pl.build_reserve} · Units: ${uCount}/${maxUnits} (built ${pl.units_built}) · Bridges: ${pl.claimed_bridges?.length ?? 0}`;
    refs.pCards[i].classList.toggle('leading', scores[i] > scores[1 - i]);
  }

  const totalSteps = Math.max(0, (replay.steps?.length ?? 1) - 1);
  const tide = obs.tide;
  refs.tideCountdown.textContent = tide ? `Tide Shift: ${pluralize(tide.turns_to_flip, 'step')} to go` : '';
  refs.tideCountdown.style.display = tide ? '' : 'none';

  // Measure directly from the container minus the active meta chrome so the stage stays centered as a tight unit.
  refs.canvas.style.width = '0px';
  refs.canvas.style.height = '0px';
  const rootRect = refs.root.getBoundingClientRect();
  const rootStyle = getComputedStyle(refs.root);
  const stageStyle = getComputedStyle(refs.stage);
  const padX = (parseFloat(rootStyle.paddingLeft) || 0) + (parseFloat(rootStyle.paddingRight) || 0);
  const padY = (parseFloat(rootStyle.paddingTop) || 0) + (parseFloat(rootStyle.paddingBottom) || 0);
  const innerW = Math.max(0, (rootRect.width || 860) - padX);
  const innerH = Math.max(0, (rootRect.height || 560) - padY);
  const isStacked = stageStyle.flexDirection === 'column';
  if (!isStacked && refs.isDialogOpen()) {
    refs.closeDialog();
  }
  const gap = parseFloat(isStacked ? stageStyle.rowGap : stageStyle.columnGap) || parseFloat(stageStyle.gap) || 14;
  const chromeRect = isStacked ? refs.mobileBar.getBoundingClientRect() : refs.metaPanel.getBoundingClientRect();
  const availW = isStacked ? innerW : innerW - chromeRect.width - gap;
  const availH = isStacked ? innerH - chromeRect.height - gap : innerH;
  const cssSize = Math.max(180, Math.floor(Math.min(availW, availH) - 2));
  const dpr = window.devicePixelRatio || 1;
  refs.canvas.style.width = `${cssSize}px`;
  refs.canvas.style.height = `${cssSize}px`;
  const targetPx = Math.floor(cssSize * dpr);
  if (refs.canvas.width !== targetPx || refs.canvas.height !== targetPx) {
    refs.canvas.width = targetPx;
    refs.canvas.height = targetPx;
  }

  const ctx = refs.canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssSize, cssSize);

  const size = board.size || board.tiles.length;
  const cell = cssSize / size;
  let bleachedLeft = 0;
  let restoredThisStep = 0;

  if (!spritesReady) {
    pendingSpriteRedraws.set(parent, options);
  }

  // 1a. Ocean backdrop, grid lines, and wavy current lanes.
  ctx.fillStyle = BOARD_WATER_FILL;
  ctx.fillRect(0, 0, cssSize, cssSize);
  ctx.strokeStyle = BOARD_GRID_STROKE;
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  for (let i = 1; i < size; i++) {
    const pos = i * cell;
    ctx.moveTo(pos, 0);
    ctx.lineTo(pos, cssSize);
    ctx.moveTo(0, pos);
    ctx.lineTo(cssSize, pos);
  }
  ctx.stroke();

  if (board.currents) {
    drawCurrentLanes(ctx, board.currents, board.tiles, size, cell);
  }

  // 1b. Coral tiles, freshly restored flashes, and current chevrons over blooming coral.
  for (let y = 0; y < size; y++) {
    const row = board.tiles[y];
    const currRow = board.currents?.[y];
    for (let x = 0; x < size; x++) {
      const t = row[x];
      const px = x * cell;
      const py = y * cell;

      if (t === 1 || t === 2 || t === 3) {
        if (t === 1) bleachedLeft++;
        const sheet = CORAL_SHEETS[t];
        if (sheet && sheet.complete && sheet.naturalWidth > 0) {
          drawCoralTile(ctx, sheet, board.tiles, size, x, y, cell, dpr);
        } else if (t === 1) {
          ctx.fillStyle = '#d6ccb8';
          ctx.fillRect(px, py, cell, cell);
          ctx.strokeStyle = '#b4a892';
          ctx.lineWidth = 0.75;
          ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
        } else {
          const team = t - 2;
          ctx.fillStyle = TEAM_CORAL_FILL[team];
          ctx.fillRect(px, py, cell, cell);
          ctx.strokeStyle = TEAM_CORAL_STROKE[team];
          ctx.lineWidth = 0.75;
          ctx.strokeRect(px + 0.5, py + 0.5, cell - 1, cell - 1);
        }

        if ((t === 2 || t === 3) && prevTiles?.[y]?.[x] === 1) {
          restoredThisStep++;
          ctx.strokeStyle = '#d4a017';
          ctx.lineWidth = Math.max(1.5, cell * 0.12);
          ctx.strokeRect(px + 1, py + 1, cell - 2, cell - 2);
        }

        // Blooming coral tiles on current lanes still boost fish dashes.
        const dir = currRow?.[x];
        if (dir && (t === 2 || t === 3)) {
          drawCoralCurrentChevron(ctx, px + cell / 2, py + cell / 2, cell, dir);
        }
      }
    }
  }

  // Outer sketched board border.
  ctx.strokeStyle = '#3c3b37';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(0.75, 0.75, cssSize - 1.5, cssSize - 1.5);

  // 2. Fragments (scallop shell = calcium, seaweed tuft = algae).
  for (const frag of board.fragments ?? []) {
    const [fx, fy] = frag.pos;
    const cx = (fx + 0.5) * cell;
    const cy = (fy + 0.5) * cell;
    const sprite = FRAGMENT_SPRITES[frag.kind];
    if (sprite && sprite.complete && sprite.naturalWidth > 0) {
      const sz = cell * 0.82;
      ctx.drawImage(sprite, cx - sz / 2, cy - sz / 2, sz, sz);
    } else {
      const r = cell * 0.23;
      if (frag.kind === 'CALCIUM') {
        ctx.fillStyle = '#ffffff';
        ctx.strokeStyle = '#4a5568';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(cx, cy - r);
        ctx.lineTo(cx + r, cy);
        ctx.lineTo(cx, cy + r);
        ctx.lineTo(cx - r, cy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.fillStyle = '#2e8b57';
        ctx.beginPath();
        ctx.arc(cx, cy, r * 0.85, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    if (frag.count > 1 && cell >= 13) {
      const tx = (fx + 0.96) * cell;
      const ty = (fy + 0.98) * cell;
      ctx.font = `700 ${Math.max(7, Math.floor(cell * 0.34))}px Inter, sans-serif`;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'bottom';
      ctx.strokeStyle = BOARD_WATER_FILL;
      ctx.lineWidth = 2.5;
      ctx.lineJoin = 'round';
      ctx.strokeText(`${frag.count}`, tx, ty);
      ctx.fillStyle = '#111111';
      ctx.fillText(`${frag.count}`, tx, ty);
    }
  }

  // 3. Stashes on blooming coral (bottom-left colored squares).
  for (const stash of board.stashes ?? []) {
    const [sx, sy] = stash.pos;
    const items: string[] = [];
    if (stash.bio_cement > 0) items.push('#d4a017');
    if (stash.calcium > 0) items.push('#ffffff');
    if (stash.algae > 0) items.push('#2e8b57');
    const box = Math.max(3, cell * 0.2);
    items.forEach((col, i) => {
      const bx = sx * cell + 1 + i * (box + 1);
      const by = (sy + 1) * cell - box - 1;
      ctx.fillStyle = col;
      ctx.fillRect(bx, by, box, box);
      ctx.strokeStyle = '#222222';
      ctx.lineWidth = 0.7;
      ctx.strokeRect(bx, by, box, box);
    });
  }

  // 4. Nurseries.
  for (const nursery of nurseries) {
    const [nx, ny] = nursery.pos;
    drawNursery(ctx, nursery, nx * cell, ny * cell, cell);
  }

  // 5. Previous-step move trails (slate for 1-tile moves, cased bright gold for 2-tile current dashes).
  ctx.save();
  ctx.lineCap = 'round';
  for (let p = 0; p < 2; p++) {
    const prevUnits = prevPlayers[p]?.units ?? {};
    for (const [uid, unit] of Object.entries(players[p].units ?? {})) {
      const prev = prevUnits[uid];
      if (!prev) continue;
      const dist = Math.abs(unit.pos[0] - prev.pos[0]) + Math.abs(unit.pos[1] - prev.pos[1]);
      if (dist === 0) continue;
      const x1 = (prev.pos[0] + 0.5) * cell;
      const y1 = (prev.pos[1] + 0.5) * cell;
      const x2 = (unit.pos[0] + 0.5) * cell;
      const y2 = (unit.pos[1] + 0.5) * cell;
      if (dist >= 2) {
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.strokeStyle = 'rgba(140, 96, 0, 0.9)';
        ctx.lineWidth = Math.max(3.6, cell * 0.22);
        ctx.stroke();
        ctx.strokeStyle = '#f5c518';
        ctx.lineWidth = Math.max(2, cell * 0.13);
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.strokeStyle = 'rgba(72, 95, 112, 0.55)';
        ctx.lineWidth = Math.max(1.2, cell * 0.08);
        ctx.stroke();
      }
    }
  }
  ctx.restore();

  // 6. Units.
  for (let p = 0; p < 2; p++) {
    for (const unit of Object.values(players[p].units ?? {})) {
      const [ux, uy] = unit.pos;
      drawUnit(ctx, unit, p, ux * cell, uy * cell, cell);
    }
  }

  // 7. Nursery summary strip & status bar.
  updateNurseryStrip(refs.nurseryStrip, nurseries, names);

  refs.statusMain.textContent = '';
  const failed = stepData
    .map((entry, idx) => ({ status: entry?.status ?? '', idx }))
    .filter((x) => FORFEIT_STATUSES.has(x.status));
  const isDone = failed.length > 0 || stepData.every((entry) => entry?.status === 'DONE') || step >= totalSteps;

  if (failed.length === 1) {
    const loser = failed[0];
    const winnerName = names[1 - loser.idx];
    const msg = document.createElement('span');
    msg.textContent = `${winnerName} wins!`;
    const reason = document.createElement('span');
    reason.className = 'forfeit-reason';
    reason.textContent = `(${names[loser.idx]} ${FORFEIT_TEXT[loser.status] ?? 'forfeited'})`;
    refs.statusMain.append(msg, reason);
  } else if (failed.length > 1) {
    const reason = document.createElement('span');
    reason.className = 'forfeit-reason';
    reason.textContent = `Match ended with errors (${failed.map((f) => `${names[f.idx]} ${FORFEIT_TEXT[f.status] ?? 'forfeited'}`).join(', ')})`;
    refs.statusMain.appendChild(reason);
  } else if (isDone) {
    if (scores[0] === scores[1]) {
      refs.statusMain.textContent = `Draw ${scores[0]} – ${scores[1]} · Bleached coral left: ${bleachedLeft}`;
    } else {
      const winnerName = scores[0] > scores[1] ? names[0] : names[1];
      refs.statusMain.textContent = `Winner: ${winnerName} (${scores[0]} – ${scores[1]}) · Bleached coral left: ${bleachedLeft}`;
    }
  } else {
    const restoreNote = restoredThisStep > 0 ? ` · +${restoredThisStep} restored` : '';
    refs.statusMain.textContent = `Bleached coral left: ${bleachedLeft}${restoreNote}`;
  }
}
