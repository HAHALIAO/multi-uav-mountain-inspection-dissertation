"""
step3_joint_experiment.py — Chapter 5 实验
============================================
多无人机联合优化综合验证

结合 step1（IK-means聚类）+ step2（IPSO路径规划）的完整流程，
在三种复杂地形下进行多机协同巡检实验。

地形（多机，更复杂）：
  C1: Medium Mountain   500m 高差，1km×1km
  C2: Complex Alpine    800m 高差，1km×1km
  C3: Rugged Highland  1000m 高差，1km×1km

读取 step1 保存的 session/ 数据（地形+聚类结果），
可直接运行也可与step1独立运行。

运行：
  python step3_joint_experiment.py
"""

import os, math, time, json, csv, argparse, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
#  参数（多机，复杂场景）
# ──────────────────────────────────────────────
WORLD    = 3000.0   # 仿真区域 3km × 3km（多机全局场景，与Chapter 3一致）
GRID     = 100
N_WP     = 180
SAFE_H   = 30.0
V_CRUISE = 12.0
MIN_SEP  = 150.0    # task-point minimum spacing (m), relaxed for 180-point validation
M_MIN, M_MAX = 3, 7
N_TRIALS = 30       # 统计重复次数，与Chapter 3一致

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SES_DIR = os.path.join(BASE_DIR, 'session_chapter3_elbow')
OUT_DIR = os.path.join(BASE_DIR, 'figures_chapter5_aligned_final')

# 目标函数权重（与Chapter 4一致）
W_PATH = 0.65
W_ALT  = 0.15
W_TURN = 0.20
JOINT_WEIGHTS = {
    'J_max_mean':          0.50,   # makespan，核心指标
    'J_sum_mean':          0.40,   # 总代价，反映整体路径效率
    'safety_penalty_mean': 0.10,   # 安全惩罚，兜底约束
}
OVERLAP_MIN_DIST  = 105.0   # 最小横向间距 (m)，原35m × 3
DEPOT_EXCLUSION_R = 165.0   # 起降区排除半径 (m)，原55m × 3
OVERLAP_PENALTY_W = 12.0    # 保留定义但目标函数中已移除
VERTICAL_SEP      = 25.0    # 高度分层间隔 (m)，与范围无关

plt.rcParams.update({
    'font.family':     'serif',
    'font.serif':      ['Times New Roman', 'DejaVu Serif'],
    'font.size':       9,
    'axes.titlesize':  10,
    'axes.titleweight': 'bold',
    'axes.labelsize':  9,
    'legend.fontsize': 8,
    'savefig.dpi':     300,
    'savefig.format':  'png',
    'axes.unicode_minus': False,
})

def save_figure(fig, save_path):
    """Save publication-ready raster and vector copies."""
    png_path = save_path
    pdf_path = os.path.splitext(save_path)[0] + '.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    try:
        fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    except PermissionError:
        print(f"  [Warning] PDF is open or locked; skipped: {pdf_path}")
    plt.close(fig)
    print(f"  -> {png_path}")
    if os.path.exists(pdf_path):
        print(f"  -> {pdf_path}")

def polish_axis(ax, grid_axis='both'):
    ax.set_facecolor('white')
    ax.grid(True, axis=grid_axis, alpha=0.22, linestyle='--', linewidth=0.5, color='#9aa0a6')
    for spine in ax.spines.values():
        spine.set_color('#8a8f98')
        spine.set_linewidth(0.8)
    ax.tick_params(direction='out', length=3, width=0.8, colors='#2f3437')


CLUSTER_COLORS = [
    '#1B9E77', '#D95F02', '#7570B3',
    '#E7298A', '#66A61E', '#E6AB02',
    '#A6761D', '#1F78B4', '#B15928',
    '#6A3D9A',
]

# 四条完整流程（用于消融/对比）
PIPELINE_NAMES = [
    'IK-means + IPSO',    # 完整方案（本文方法）
    'StdKmeans + IPSO',   # 只改聚类
    'IK-means + StdPSO',  # 只改规划
    'StdKmeans + StdPSO', # 全基线
]

# 章节5三个场景
CHAPTER5_SCENES = [
    {'level': 1, 'name': 'Medium Mountain', 'octaves': 5, 'h_max': 500, 'scale': 40, 'seed': 42},
    {'level': 2, 'name': 'Complex Alpine',  'octaves': 7, 'h_max': 800, 'scale': 35, 'seed': 77},
    {'level': 3, 'name': 'Rugged Highland', 'octaves': 8, 'h_max': 1000,'scale': 30, 'seed': 99},
]

# ──────────────────────────────────────────────
#  从 step1/step2 导入核心函数
#  （直接复制，避免 import 路径问题）
# ──────────────────────────────────────────────

# —— 地形 ——
def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)

def _lerp(a, b, t):
    return a + t * (b - a)

def _grad(h, x, y):
    h &= 3
    u = x if h < 2 else y
    v = y if h < 2 else x
    return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)

def _perlin(x, y, perm):
    import random as _rnd
    xi = int(math.floor(x)) & 255
    yi = int(math.floor(y)) & 255
    xf = x - math.floor(x)
    yf = y - math.floor(y)
    u, v = _fade(xf), _fade(yf)
    aa = perm[perm[xi]+yi]; ab = perm[perm[xi]+yi+1]
    ba = perm[perm[xi+1]+yi]; bb = perm[perm[xi+1]+yi+1]
    return _lerp(_lerp(_grad(aa,xf,yf),   _grad(ba,xf-1,yf),  u),
                 _lerp(_grad(ab,xf,yf-1), _grad(bb,xf-1,yf-1),u), v)

def make_terrain(octaves=5, h_max=500., scale=40, seed=42):
    import random as _rnd
    _rnd.seed(seed)
    perm = list(range(256)); _rnd.shuffle(perm); perm *= 2
    h = np.zeros((GRID, GRID))
    for i in range(GRID):
        for j in range(GRID):
            val, amp, freq = 0., 1., 1.
            for _ in range(octaves):
                val += _perlin(i/scale*freq, j/scale*freq, perm) * amp
                amp *= 0.5; freq *= 2.
            h[i, j] = val
    h = gaussian_filter(h, sigma=1.2)
    mn, mx = h.min(), h.max()
    return (h - mn) / (mx - mn + 1e-9) * h_max



def try_load_tif(tif_path, h_max=800.):
    """Load a real DEM GeoTIFF/TIF and resample it to the simulation grid."""
    try:
        import rasterio
        from scipy.ndimage import zoom
        with rasterio.open(tif_path) as src:
            raw = src.read(1).astype(float)
            nodata = src.nodata
        if nodata is not None:
            raw[raw == nodata] = np.nan
        raw[raw < -9000] = np.nan
        if np.isnan(raw).all():
            raise ValueError('DEM contains no valid elevation cells')
        raw = np.nan_to_num(raw, nan=float(np.nanmean(raw)))
        factors = (GRID / raw.shape[0], GRID / raw.shape[1])
        dem = zoom(raw, factors, order=1)[:GRID, :GRID]
        mn, mx = float(np.min(dem)), float(np.max(dem))
        print(f"    [TIF] loaded {tif_path}; source range=({mn:.1f}, {mx:.1f}) m")
        return (dem - mn) / (mx - mn + 1e-9) * h_max
    except Exception as e:
        raise RuntimeError(f'Failed to load TIF terrain: {e}')

def get_height(x, y, terrain):
    g  = terrain.shape[0]
    xi = min(max(x / WORLD * (g-1), 0), g-2)
    yi = min(max(y / WORLD * (g-1), 0), g-2)
    x0, y0 = int(xi), int(yi)
    dx, dy  = xi-x0, yi-y0
    return (terrain[x0,y0]*(1-dx)*(1-dy) + terrain[x0+1,y0]*dx*(1-dy) +
            terrain[x0,y0+1]*(1-dx)*dy   + terrain[x0+1,y0+1]*dx*dy)

def get_slope(x, y, terrain, eps=25.):
    sx = abs(get_height(x+eps,y,terrain) - get_height(x-eps,y,terrain)) / (2*eps)
    sy = abs(get_height(x,y+eps,terrain) - get_height(x,y-eps,terrain)) / (2*eps)
    return math.sqrt(sx**2 + sy**2)

def make_waypoints(terrain, seed=42):
    rng = np.random.RandomState(seed)
    pts = []
    att = 0
    while len(pts) < N_WP and att < N_WP * 500:
        att += 1
        x = rng.uniform(80, WORLD-80)
        y = rng.uniform(80, WORLD-80)
        if any(math.hypot(x-p[0], y-p[1]) < MIN_SEP for p in pts):
            continue
        tz = get_height(x, y, terrain)
        sl = get_slope(x, y, terrain)
        w  = round(min(max(1.0 + sl*2.0, 0.5), 3.0), 2)
        pts.append((round(x,1), round(y,1), round(tz+SAFE_H,1), w))
    while len(pts) < N_WP:
        x = rng.uniform(80, WORLD-80)
        y = rng.uniform(80, WORLD-80)
        pts.append((round(x,1), round(y,1),
                    round(get_height(x,y,terrain)+SAFE_H,1), 1.0))
    return pts

def make_depot(terrain):
    cx, cy = WORLD/2, WORLD/2
    return (cx, cy, get_height(cx,cy,terrain) + SAFE_H + 10.)


# —— 聚类 ——
def weighted_dist(p, c, alpha=1.0, beta=0.35, h_range=1000.0):
    dx = (p[0] - c[0]) / WORLD
    dy = (p[1] - c[1]) / WORLD
    dz = (p[2] - c[2]) / max(h_range, 1e-9)
    return WORLD * math.sqrt(alpha * (dx * dx + dy * dy) + beta * dz * dz)

def weighted_cost_norm(p, c, alpha=1.0, beta=0.35, h_range=1000.0):
    dx = (p[0] - c[0]) / WORLD
    dy = (p[1] - c[1]) / WORLD
    dz = (p[2] - c[2]) / max(h_range, 1e-9)
    return alpha * (dx * dx + dy * dy) + beta * dz * dz

def ikmeans(pts, M, n_init=8, max_iter=100, seed=42, beta=0.35, h_range=1000.0):
    n = len(pts)
    best_sse, best_labels = float('inf'), None
    for tr in range(n_init):
        rng = np.random.RandomState(seed+tr)
        chosen = [rng.randint(n)]
        for _ in range(1, M):
            d2 = [min(weighted_dist(pts[i], pts[c], beta=beta, h_range=h_range)**2 for c in chosen)
                  for i in range(n)]
            tot = sum(d2)+1e-12
            probs = [d/tot for d in d2]
            cumul = 0.; r = rng.rand()
            for i, p in enumerate(probs):
                cumul += p
                if cumul >= r: chosen.append(i); break
            else: chosen.append(n-1)
        centers = [list(pts[i]) for i in chosen]
        labels  = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            nl = np.array([min(range(M),
                               key=lambda k: weighted_dist(pts[i], tuple(centers[k]),
                                                           beta=beta, h_range=h_range))
                           for i in range(n)])
            if np.array_equal(nl, labels): break
            labels = nl
            for k in range(M):
                m = [pts[i] for i in range(n) if labels[i]==k]
                if m: centers[k] = list(np.mean(m,axis=0))
        sse = sum(weighted_dist(pts[i], tuple(centers[labels[i]]),
                                beta=beta, h_range=h_range)**2
                  for i in range(n))
        if sse < best_sse: best_sse=sse; best_labels=labels.copy()
    return best_labels

def workload_aware_ikmeans(pts, M, depot, n_init=8, max_iter=100, seed=42,
                           beta=0.75, h_range=1000.0, gamma=0.18, eta=0.06):
    n = len(pts)
    target = max(n / max(M, 1), 1e-9)
    best_score, best_labels = float('inf'), None
    for tr in range(n_init):
        rng = np.random.RandomState(seed + tr)
        chosen = [rng.randint(n)]
        for _ in range(1, M):
            d2 = [min(weighted_cost_norm(pts[i], pts[c], beta=beta, h_range=h_range)
                      for c in chosen) for i in range(n)]
            tot = sum(d2) + 1e-12
            probs = [d / tot for d in d2]
            cumul = 0.0
            r = rng.rand()
            for i, p in enumerate(probs):
                cumul += p
                if cumul >= r:
                    chosen.append(i)
                    break
            else:
                chosen.append(n - 1)

        centers = [list(pts[i]) for i in chosen]
        labels = np.full(n, -1, dtype=int)
        for _ in range(max_iter):
            new_labels = np.full(n, -1, dtype=int)
            counts = np.zeros(M, dtype=float)
            for i in rng.permutation(n):
                costs = []
                for k in range(M):
                    terrain_cost = weighted_cost_norm(
                        pts[i], tuple(centers[k]), beta=beta, h_range=h_range)
                    overload = ((counts[k] + 1.0) / target) ** 2
                    depot_cost = math.hypot(centers[k][0] - depot[0],
                                            centers[k][1] - depot[1]) / WORLD
                    costs.append(terrain_cost + gamma * overload + eta * depot_cost)
                k_best = int(np.argmin(costs))
                new_labels[i] = k_best
                counts[k_best] += 1.0
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for k in range(M):
                members = [pts[i] for i in range(n) if labels[i] == k]
                if members:
                    centers[k] = list(np.mean(members, axis=0))

        score = allocation_score(pts, labels, M, depot=depot, h_range=h_range)
        if score < best_score:
            best_score = score
            best_labels = labels.copy()
    return best_labels

def std_kmeans(pts, M, n_init=8, max_iter=100, seed=42):
    n = len(pts)
    best_sse, best_labels = float('inf'), None
    for tr in range(n_init):
        rng = np.random.RandomState(seed+tr)
        chosen  = list(rng.choice(n, M, replace=False))
        centers = [list(pts[i]) for i in chosen]
        labels  = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            nl = np.array([min(range(M),
                               key=lambda k: (pts[i][0]-centers[k][0])**2
                                           + (pts[i][1]-centers[k][1])**2)
                           for i in range(n)])
            if np.array_equal(nl, labels): break
            labels = nl
            for k in range(M):
                m = [pts[i] for i in range(n) if labels[i]==k]
                if m: centers[k] = list(np.mean(m,axis=0))
        sse = sum((pts[i][0]-centers[labels[i]][0])**2
                + (pts[i][1]-centers[labels[i]][1])**2
                for i in range(n))
        if sse < best_sse: best_sse=sse; best_labels=labels.copy()
    return best_labels

def compute_lbd(labels, M):
    sizes = [int(np.sum(labels == k)) for k in range(M)]
    return min(sizes) / (max(sizes) + 1e-9)

def compute_acav(pts, labels, M):
    vals = []
    for k in range(M):
        zs = [pts[i][2] for i in range(len(pts)) if labels[i] == k]
        if len(zs) > 1:
            vals.append(float(np.var(zs)))
    return float(np.mean(vals)) if vals else 0.

def point_height_range(pts):
    zs = [float(p[2]) for p in pts]
    return max(max(zs) - min(zs), 1.0) if zs else 1000.0

def compute_workload_metrics(pts, labels, M, depot, h_range=1000.0):
    workloads = []
    for k in range(M):
        members = [pts[i] for i in range(len(pts)) if labels[i] == k]
        if not members:
            workloads.append(0.0)
            continue
        coords = np.array([[p[0], p[1], p[2]] for p in members], dtype=float)
        center = np.mean(coords, axis=0)
        depot_dist = math.hypot(center[0] - depot[0], center[1] - depot[1]) / WORLD
        radial = float(np.mean([
            math.hypot(p[0] - center[0], p[1] - center[1]) / WORLD
            for p in members
        ]))
        alt_std = float(np.std([p[2] for p in members])) / max(h_range, 1e-9)
        task_load = len(members) / max(len(pts), 1)
        workloads.append(0.35 * depot_dist + 0.35 * radial
                         + 0.20 * alt_std + 0.10 * task_load)
    workloads = np.asarray(workloads, dtype=float)
    mean_w = float(np.mean(workloads)) + 1e-12
    return {
        'WBI': float(np.std(workloads) / mean_w),
        'EMP': float(np.max(workloads)),
    }

def compute_wsse(pts, labels, M, h_range=1000.0):
    total = 0.
    for k in range(M):
        members = [pts[i] for i in range(len(pts)) if labels[i] == k]
        if not members:
            continue
        weights = np.array([p[3] if len(p) > 3 else 1.0 for p in members], dtype=float)
        coords = np.array([[p[0], p[1], p[2]] for p in members], dtype=float)
        center = np.average(coords, axis=0, weights=weights)
        for p, w in zip(members, weights):
            total += w * weighted_dist(p, center, beta=0.75, h_range=h_range)**2
    return total

IK_BETA_CANDIDATES = (0.15, 0.35, 0.75, 1.25, 1.75)

def compute_xy_wsse(pts, labels, M):
    total = 0.0
    n_total = 0.0
    for k in range(M):
        members = [pts[i] for i in range(len(pts)) if labels[i] == k]
        if not members:
            continue
        weights = np.array([p[3] if len(p) > 3 else 1.0 for p in members], dtype=float)
        coords = np.array([[p[0], p[1]] for p in members], dtype=float)
        cx, cy = np.average(coords, axis=0, weights=weights)
        for p, w in zip(members, weights):
            dx = (p[0] - cx) / WORLD
            dy = (p[1] - cy) / WORLD
            total += w * (dx * dx + dy * dy)
            n_total += w
    return total / max(n_total, 1e-9)

def allocation_score(pts, labels, M, depot=None, h_range=1000.0):
    nwsse = compute_wsse(pts, labels, M, h_range=h_range) / max(len(pts), 1)
    xy = compute_xy_wsse(pts, labels, M)
    acav = compute_acav(pts, labels, M) / max(h_range * h_range, 1e-9)
    if depot is None:
        return 0.45 * nwsse + 0.25 * xy + 0.30 * acav
    wm = compute_workload_metrics(pts, labels, M, depot, h_range=h_range)
    return 0.35 * nwsse + 0.25 * acav + 0.30 * wm['WBI'] + 0.10 * wm['EMP']

def adaptive_ikmeans(pts, M, n_init=8, max_iter=100, seed=42,
                     h_range=1000.0, depot=None):
    best_score = float('inf')
    best_labels = None
    for offset, beta in enumerate(IK_BETA_CANDIDATES):
        if depot is None:
            labels = ikmeans(
                pts, M, n_init=n_init, max_iter=max_iter,
                seed=seed + offset * 997, beta=beta, h_range=h_range
            )
        else:
            labels = workload_aware_ikmeans(
                pts, M, depot, n_init=n_init, max_iter=max_iter,
                seed=seed + offset * 997, beta=beta, h_range=h_range
            )
        score = allocation_score(pts, labels, M, depot=depot, h_range=h_range)
        if score < best_score:
            best_score = score
            best_labels = labels
    return best_labels

def elbow_by_max_distance(m_vals, wsse_vals):
    x = np.array(m_vals, dtype=float)
    y = np.array(wsse_vals, dtype=float)
    if len(x) <= 2 or np.max(y) - np.min(y) < 1e-12:
        return int(x[0])
    xn = (x - x.min()) / max(x.max() - x.min(), 1e-12)
    yn = (y - y.min()) / max(y.max() - y.min(), 1e-12)
    p1 = np.array([xn[0], yn[0]])
    p2 = np.array([xn[-1], yn[-1]])
    line = p2 - p1
    denom = np.linalg.norm(line) + 1e-12
    distances = [abs(np.cross(line, np.array([xi, yi]) - p1)) / denom
                 for xi, yi in zip(xn, yn)]
    return int(x[int(np.argmax(distances))])

def select_best_M(pts, seed=42, h_range=1000.0, depot=None,
                  return_records=False):
    m_vals = list(range(M_MIN, M_MAX + 1))
    wsse_vals = []
    records = []
    for M in m_vals:
        labels = adaptive_ikmeans(pts, M, n_init=5, seed=seed,
                                  h_range=h_range, depot=depot)
        wsse = float(compute_wsse(pts, labels, M, h_range=h_range))
        nwsse = wsse / max(len(pts), 1)
        acav = float(compute_acav(pts, labels, M))
        wm = compute_workload_metrics(pts, labels, M, depot, h_range=h_range) if depot is not None else {'WBI': np.nan, 'EMP': np.nan}
        sizes = [int(np.sum(labels == k)) for k in range(M)]
        wsse_vals.append(wsse)
        records.append({
            'M': M,
            'WSSE': wsse,
            'NWSSE': nwsse,
            'ACAV': acav,
            'WBI': float(wm['WBI']),
            'EMP': float(wm['EMP']),
            'min_tasks': min(sizes),
            'max_tasks': max(sizes),
            'task_balance_ratio': min(sizes) / max(max(sizes), 1),
        })
    selected = elbow_by_max_distance(m_vals, wsse_vals)
    if return_records:
        for row in records:
            row['selected'] = int(row['M'] == selected)
        return selected, records
    return selected


def export_k_selection_records(records, scene_info, save_prefix):
    """Save fleet-size selection data and a simple elbow curve."""
    csv_path = f'{save_prefix}_raw.csv'
    fields = ['scene', 'M', 'WSSE', 'NWSSE', 'ACAV', 'WBI', 'EMP',
              'min_tasks', 'max_tasks', 'task_balance_ratio', 'selected']
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            out = {'scene': scene_info['name']}
            out.update(row)
            writer.writerow(out)
    print(f"  -> {csv_path}")

    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    fig.patch.set_facecolor('white')
    m_vals = [r['M'] for r in records]
    nwsse_vals = [r['NWSSE'] for r in records]
    selected = next((r['M'] for r in records if r.get('selected')), m_vals[0])
    ax.plot(m_vals, nwsse_vals, marker='o', lw=1.8, color='#1f5a7a')
    ax.axvline(selected, color='#b4432c', ls='--', lw=1.2,
               label=f'Selected M = {selected}')
    ax.set_xlabel('Number of UAVs, M')
    ax.set_ylabel('NWSSE')
    ax.set_title(f'Fleet-Size Selection by Elbow Method\n{scene_info["name"]}')
    ax.legend(frameon=True, edgecolor='#cccccc')
    polish_axis(ax)
    plt.tight_layout()
    save_figure(fig, f'{save_prefix}_curve.png')

# —— 路径 ——
def _orientation2d(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

def _segments_intersect2d(a, b, c, d):
    return (_orientation2d(a, b, c) * _orientation2d(a, b, d) < 0 and
            _orientation2d(c, d, a) * _orientation2d(c, d, b) < 0)

def route_crossing_penalty(order, tasks, depot):
    nodes = [depot] + [tasks[i] for i in order] + [depot]
    segs = [((nodes[i][0], nodes[i][1]), (nodes[i+1][0], nodes[i+1][1]))
            for i in range(len(nodes) - 1)]
    crossings = 0
    for i in range(len(segs)):
        for j in range(i + 2, len(segs)):
            if i == 0 and j == len(segs) - 1:
                continue
            if _segments_intersect2d(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                crossings += 1
    return crossings / max(len(segs), 1)

def terrain_follow(p1, p2, terrain, n=10):
    pts_out = []
    for t in np.linspace(0,1,n+1):
        x = p1[0]+t*(p2[0]-p1[0]); y = p1[1]+t*(p2[1]-p1[1])
        z = max(p1[2]+t*(p2[2]-p1[2]), get_height(x,y,terrain)+SAFE_H)
        pts_out.append((x,y,z))
    return pts_out

def bspline_smooth(raw_pts, n_out=60):
    if len(raw_pts) < 4: return raw_pts
    xs = np.array([p[0] for p in raw_pts])
    ys = np.array([p[1] for p in raw_pts])
    zs = np.array([p[2] for p in raw_pts])
    try:
        tck, _ = splprep([xs,ys,zs], s=len(raw_pts)*5., k=3)
        xn,yn,zn = splev(np.linspace(0,1,n_out), tck)
        return list(zip(xn,yn,zn))
    except: return raw_pts

def build_path(order, tasks, depot, terrain):
    stops = [depot] + [tasks[i] for i in order] + [depot]
    raw = []
    for i in range(len(stops)-1):
        seg = terrain_follow(stops[i], stops[i+1], terrain)
        raw.extend(seg if i==0 else seg[1:])
    return [(float(x), float(y),
             max(float(z), get_height(float(x),float(y),terrain)+SAFE_H))
            for x,y,z in raw]


def path_length_3d(path):
    if not path or len(path) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(path[:-1], path[1:]):
        total += math.sqrt((b[0] - a[0])**2 +
                           (b[1] - a[1])**2 +
                           (b[2] - a[2])**2)
    return float(total)


def apply_altitude_layer(path, terrain, layer_idx, sep=VERTICAL_SEP):
    """Lift each UAV route to a distinct altitude layer for 3D deconfliction."""
    if not path:
        return []
    dz = layer_idx * sep
    layered = []
    for x, y, _ in path:
        z_layer = get_height(float(x), float(y), terrain) + SAFE_H + dz
        layered.append((float(x), float(y), float(z_layer)))
    return layered


def _xy(p):
    return float(p[0]), float(p[1])

def _dist_xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def _trim_near_depot(a, b, depot, radius=DEPOT_EXCLUSION_R):
    ax, ay = _xy(a); bx, by = _xy(b); dx, dy = depot[0], depot[1]
    length = math.hypot(bx - ax, by - ay)
    if length < 1e-9:
        return None
    da = math.hypot(ax - dx, ay - dy)
    db = math.hypot(bx - dx, by - dy)
    if da < radius:
        t = min(max((radius - da) / length, 0.0), 0.95)
        ax = ax + (bx - ax) * t
        ay = ay + (by - ay) * t
    if db < radius:
        t = min(max((radius - db) / length, 0.0), 0.95)
        bx = bx + (ax - bx) * t
        by = by + (ay - by) * t
    if math.hypot(bx - ax, by - ay) < 1e-6:
        return None
    return (ax, ay), (bx, by)

def _orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

def _segments_intersect(a, b, c, d):
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)

def _point_segment_distance(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy)

def _segment_distance(a, b, c, d):
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )

def _route_segments_from_nodes(nodes, depot):
    segments = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        trimmed = _trim_near_depot(a, b, depot)
        if trimmed is not None:
            segments.append(trimmed)
    return segments

def _route_segments_from_path(path, depot, max_segments=28):
    if len(path) < 2:
        return []
    step = max(1, len(path) // max_segments)
    coarse = path[::step]
    if coarse[-1] is not path[-1]:
        coarse.append(path[-1])
    return _route_segments_from_nodes(coarse, depot)

def route_overlap_penalty(order, tasks, depot, reserved_segments):
    if not reserved_segments:
        return 0.0
    nodes = [depot] + [tasks[i] for i in order] + [depot]
    current = _route_segments_from_nodes(nodes, depot)
    penalty = 0.0
    for a, b in current:
        for c, d in reserved_segments:
            if _segments_intersect(a, b, c, d):
                penalty += 3.0
            else:
                dist = _segment_distance(a, b, c, d)
                if dist < OVERLAP_MIN_DIST:
                    penalty += ((OVERLAP_MIN_DIST - dist) / OVERLAP_MIN_DIST) ** 2
    return penalty / max(len(current), 1)

def count_route_conflicts(paths, depot):
    conflicts = 0
    for i in range(len(paths)):
        seg_i = _route_segments_from_path(paths[i], depot)
        for j in range(i + 1, len(paths)):
            seg_j = _route_segments_from_path(paths[j], depot)
            for a, b in seg_i:
                for c, d in seg_j:
                    if _segments_intersect(a, b, c, d):
                        conflicts += 1
    return conflicts


def count_3d_route_conflicts(paths, depot, vertical_sep=VERTICAL_SEP):
    conflicts = 0
    for i in range(len(paths)):
        seg_i = _route_segments_from_path(paths[i], depot)
        for j in range(i + 1, len(paths)):
            if abs(i - j) * vertical_sep >= vertical_sep:
                continue
            seg_j = _route_segments_from_path(paths[j], depot)
            for a, b in seg_i:
                for c, d in seg_j:
                    if not _segments_intersect(a, b, c, d):
                        continue
                    zi = np.mean([p[2] for p in paths[i]]) if paths[i] else 0.0
                    zj = np.mean([p[2] for p in paths[j]]) if paths[j] else 0.0
                    if abs(zi - zj) < vertical_sep:
                        conflicts += 1
    return conflicts

# —— 目标函数 ——
_SEGMENT_COST_CACHE = {}

def _segment_stats(p1, p2, terrain):
    seg = terrain_follow(p1, p2, terrain, n=8)
    L = T = 0.0
    z_sum = z_sq_sum = 0.0
    z_count = 0
    for j in range(len(seg) - 1):
        d = math.sqrt(sum((seg[j+1][k] - seg[j][k])**2 for k in range(3)))
        L += d
        if j < len(seg) - 2:
            v1 = np.array(seg[j+1]) - np.array(seg[j])
            v2 = np.array(seg[j+2]) - np.array(seg[j+1])
            n1 = np.linalg.norm(v1) + 1e-9
            n2 = np.linalg.norm(v2) + 1e-9
            cos_a = min(max(np.dot(v1, v2) / (n1 * n2), -1.), 1.)
            T += 1. - cos_a
        z = seg[j][2]
        z_sum += z
        z_sq_sum += z * z
        z_count += 1
    return L, T, z_sum, z_sq_sum, z_count

def _get_segment_matrix(tasks, depot, terrain):
    key = (id(tasks), id(depot), id(terrain), len(tasks))
    cached = _SEGMENT_COST_CACHE.get(key)
    if cached is not None:
        return cached
    nodes = [depot] + list(tasks)
    n = len(nodes)
    matrix = [[None for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                matrix[i][j] = _segment_stats(nodes[i], nodes[j], terrain)
    _SEGMENT_COST_CACHE[key] = matrix
    return matrix

def order_to_cost(order, tasks, depot, terrain, reserved_segments=None, overlap_weight=OVERLAP_PENALTY_W):
    """Fast objective evaluation with an inter-UAV route-overlap penalty."""
    if not tasks:
        return 0.0
    matrix = _get_segment_matrix(tasks, depot, terrain)
    seq = [0] + [i + 1 for i in order] + [0]
    L = T = z_sum = z_sq_sum = 0.0
    z_count = 0
    for a, b in zip(seq[:-1], seq[1:]):
        seg_L, seg_T, seg_z, seg_z2, seg_n = matrix[a][b]
        L += seg_L
        T += seg_T
        z_sum += seg_z
        z_sq_sum += seg_z2
        z_count += seg_n
    mean_z = z_sum / max(z_count, 1)
    H = math.sqrt(max(z_sq_sum / max(z_count, 1) - mean_z * mean_z, 0.0))
    j_path = L / (WORLD * max(len(tasks), 1))
    j_height = H / 50.0
    j_turn = T / max(z_count - 1, 1)
    inter_uav_penalty = route_overlap_penalty(order, tasks, depot,
                                              reserved_segments or [])
    return (W_PATH * j_path + W_ALT * j_height + W_TURN * j_turn
            + 2.50 * route_crossing_penalty(order, tasks, depot)
            + overlap_weight * inter_uav_penalty)


def order_to_mission_cost(order, tasks, depot, terrain):
    """Report the original mission objective without inter-UAV deconfliction penalties."""
    return order_to_cost(order, tasks, depot, terrain,
                         reserved_segments=None, overlap_weight=0.0)

def makespan(groups, depot, terrain, AllocCls, PlanCls,
             alloc_kw, plan_kw, seed):
    """多机任务，返回最大完成时间（最慢UAV的路径代价）"""
    labels = AllocCls(groups['all_pts'],
                      groups['M'], **alloc_kw, seed=seed)
    tasks_per_uav = [[groups['all_pts'][i]
                      for i in range(len(groups['all_pts'])) if labels[i]==k]
                     for k in range(groups['M'])]
    Js = []
    for tasks in tasks_per_uav:
        if not tasks:
            Js.append(0.)
            continue
        plan_kw_copy = dict(plan_kw); plan_kw_copy['seed'] = seed
        algo = PlanCls(tasks, depot, terrain, **plan_kw_copy)
        _, J, _, _, _ = algo.run()
        Js.append(J)
    return max(Js) if Js else 0., Js

# ──────────────────────────────────────────────
#  IPSO / StdPSO（从step2复制核心，避免import）
# ──────────────────────────────────────────────
class IPSO:
    """
    Continuous random-key IPSO aligned with Chapter 4.

    Encoding: each particle is a continuous vector in [0, 1]^n, and
    argsort(pos) decodes it to the waypoint visiting order. The inter-UAV
    reserved route penalty is kept for Chapter 5 deconfliction, but the
    optimisation framework is otherwise consistent with Chapter 4.
    """
    def __init__(self, tasks, depot, terrain,
                 n_par=40, k_max=90,
                 w_max=0.9, w_min=0.35,
                 c1=1.5, c2=1.5,
                 two_opt_interval=20,
                 seed=0,
                 reserved_paths=None, overlap_weight=OVERLAP_PENALTY_W):
        self.tasks = tasks
        self.depot = depot
        self.terrain = terrain
        self.n = len(tasks)
        self.n_par = n_par
        self.k_max = k_max
        self.w_max = w_max
        self.w_min = w_min
        self.c1 = c1
        self.c2 = c2
        self.two_opt_interval = two_opt_interval
        self.reserved_paths = reserved_paths or []
        self.overlap_weight = overlap_weight
        self.reserved_segments = []
        for path in self.reserved_paths:
            self.reserved_segments.extend(_route_segments_from_path(path, self.depot))
        self.history = []
        self.rng = np.random.RandomState(seed)

    def _fitness(self, pos):
        return order_to_cost(np.argsort(pos).tolist(),
                             self.tasks, self.depot, self.terrain,
                             self.reserved_segments, self.overlap_weight)

    def _order_fitness(self, order):
        return order_to_cost(order, self.tasks, self.depot, self.terrain,
                             self.reserved_segments, self.overlap_weight)

    def _two_opt(self, order, max_iter=15):
        best = list(order)
        best_f = self._order_fitness(best)
        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1
            for i in range(self.n - 1):
                for j in range(i + 2, self.n):
                    cand = best[:i] + best[i:j+1][::-1] + best[j+1:]
                    cand_f = self._order_fitness(cand)
                    if cand_f < best_f - 1e-8:
                        best, best_f = cand, cand_f
                        improved = True
        return best, best_f

    def run(self):
        if self.n == 0:
            return [], 0., [], 0., []
        t0 = time.time()

        pos = np.zeros((self.n_par, self.n))
        for i in range(self.n_par):
            x = 0.1 + 0.8 * (i / self.n_par)
            for j in range(self.n):
                x = 3.9 * x * (1 - x)
                pos[i, j] = np.clip(x, 1e-6, 1 - 1e-6)

        vel = self.rng.uniform(-0.1, 0.1, pos.shape)
        pbp = pos.copy()
        pbf = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
        gi = pbf.argmin()
        gbp = pbp[gi].copy()
        gbf = pbf[gi]

        for k in range(self.k_max):
            w = self.w_max - (self.w_max - self.w_min) * k / self.k_max
            r1 = self.rng.rand(self.n_par, self.n)
            r2 = self.rng.rand(self.n_par, self.n)
            vel = np.clip(w * vel
                          + self.c1 * r1 * (pbp - pos)
                          + self.c2 * r2 * (gbp - pos),
                          -0.5, 0.5)
            pos = np.clip(pos + vel, 0, 1)
            fit = np.array([self._fitness(pos[i]) for i in range(self.n_par)])

            imp = fit < pbf
            pbp[imp] = pos[imp].copy()
            pbf[imp] = fit[imp]
            gi2 = pbf.argmin()
            if pbf[gi2] < gbf:
                gbp = pbp[gi2].copy()
                gbf = pbf[gi2]

            if (k + 1) % self.two_opt_interval == 0:
                cur_order = np.argsort(gbp).tolist()
                refined, refined_f = self._two_opt(cur_order)
                if refined_f < gbf:
                    gbf = refined_f
                    gbp = np.zeros(self.n)
                    for rank, idx in enumerate(refined):
                        gbp[idx] = (rank + 1) / (self.n + 1)
                    best_p = pbf.argmin()
                    pbp[best_p] = gbp.copy()
                    pbf[best_p] = gbf

            self.history.append(gbf)

        order = np.argsort(gbp).tolist()
        path = build_path(order, self.tasks, self.depot, self.terrain)
        return order, gbf, self.history, time.time() - t0, path

class StdPSO:
    """Continuous random-key standard PSO aligned with Chapter 4."""
    def __init__(self, tasks, depot, terrain,
                 n_par=40, k_max=90,
                 w=0.729, c1=1.5, c2=1.5, seed=0,
                 reserved_paths=None, overlap_weight=OVERLAP_PENALTY_W):
        self.tasks = tasks
        self.depot = depot
        self.terrain = terrain
        self.n = len(tasks)
        self.n_par = n_par
        self.k_max = k_max
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.history = []
        self.reserved_paths = reserved_paths or []
        self.overlap_weight = overlap_weight
        self.reserved_segments = []
        for path in self.reserved_paths:
            self.reserved_segments.extend(_route_segments_from_path(path, self.depot))
        self.rng = np.random.RandomState(seed)

    def _fitness(self, pos):
        return order_to_cost(np.argsort(pos).tolist(),
                             self.tasks, self.depot, self.terrain,
                             self.reserved_segments, self.overlap_weight)

    def run(self):
        if self.n == 0:
            return [], 0., [], 0., []
        t0 = time.time()
        pos = self.rng.uniform(0, 1, (self.n_par, self.n))
        vel = self.rng.uniform(-0.1, 0.1, pos.shape)
        pbp = pos.copy()
        pbf = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
        gi = pbf.argmin()
        gbp = pbp[gi].copy()
        gbf = pbf[gi]
        for _ in range(self.k_max):
            r1 = self.rng.rand(self.n_par, self.n)
            r2 = self.rng.rand(self.n_par, self.n)
            vel = np.clip(self.w * vel
                          + self.c1 * r1 * (pbp - pos)
                          + self.c2 * r2 * (gbp - pos),
                          -0.5, 0.5)
            pos = np.clip(pos + vel, 0, 1)
            fit = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
            imp = fit < pbf
            pbp[imp] = pos[imp].copy()
            pbf[imp] = fit[imp]
            gi2 = pbf.argmin()
            if pbf[gi2] < gbf:
                gbp = pbp[gi2].copy()
                gbf = pbf[gi2]
            self.history.append(gbf)
        order = np.argsort(gbp).tolist()
        path = build_path(order, self.tasks, self.depot, self.terrain)
        return order, gbf, self.history, time.time() - t0, path

# ──────────────────────────────────────────────
#  四流程联合实验
# ──────────────────────────────────────────────
def run_one_pipeline(pts, depot, terrain, M,
                     use_ikmeans, use_ipso, seed, plan_iter=60,
                     n_particles=40):
    """
    运行一条完整流程：
    聚类（IK-means 或 StdKmeans） + 路径规划（IPSO 或 StdPSO）
    返回各UAV的目标函数值列表
    """
    # 聚类
    h_range = point_height_range(pts)
    if use_ikmeans:
        labels = adaptive_ikmeans(pts, M, n_init=5, seed=seed,
                                  h_range=h_range, depot=depot)
    else:
        labels = std_kmeans(pts, M, n_init=5, seed=seed)

    groups = [[pts[i] for i in range(len(pts)) if labels[i]==k]
              for k in range(M)]

    Js = []
    paths = []
    for k, tasks in enumerate(groups):
        if not tasks:
            Js.append(0.); paths.append([]); continue
        if use_ipso:
            algo = IPSO(tasks, depot, terrain, n_par=n_particles, k_max=plan_iter,
                        seed=seed, reserved_paths=paths)
        else:
            algo = StdPSO(tasks, depot, terrain, n_par=n_particles, k_max=plan_iter,
                          seed=seed, reserved_paths=paths)
        order, _, _, _, path = algo.run()
        Js.append(order_to_mission_cost(order, tasks, depot, terrain))
        paths.append(apply_altitude_layer(path, terrain, k))

    return {
        'J_max':  max(Js),        # makespan（最慢UAV）
        'J_sum':  sum(Js),        # 总代价
        'J_mean': float(np.mean(Js)),
        'Js':     Js,
        'paths':  paths,
        'labels': labels,
    }

def run_all_trials(pts, depot, terrain, M,
                   n_trials=N_TRIALS, base_seed=42, plan_iter=60,
                   n_particles=40, progress_every=1, scene_name=''):
    """
    对四条流程重复实验，收集统计结果。

    设计原则：
    - 聚类（IK-means / StdKmeans）对每条流程只执行一次，使用固定种子。
      聚类是确定性步骤，对同一场景重复跑没有意义，且不应引入跨trial差异。
    - 路径规划（IPSO / StdPSO）每个trial使用不同种子，
      真实反映随机优化算法的方差。
    - 同一trial内，四条流程使用相同的规划种子，保证对比公平。
    """
    pipeline_cfgs = [
        (True,  True,  'IK-means + IPSO'),
        (False, True,  'StdKmeans + IPSO'),
        (True,  False, 'IK-means + StdPSO'),
        (False, False, 'StdKmeans + StdPSO'),
    ]
    records = {name: {'J_max':[], 'J_sum':[], 'J_mean':[],
                      'T_max':[], 'T_sum':[], 'runtime':[],
                      'load_imbalance':[], 'task_imbalance':[],
                      'safety_penalty':[], 'curve':[]}
               for _,_,name in pipeline_cfgs}
    raw_rows = []

    # 聚类只跑一次（固定种子，确定性结果）
    cluster_seed = base_seed
    precomputed_labels = {}
    h_range = point_height_range(pts)
    for use_ik, _, name in pipeline_cfgs:
        key = 'ik' if use_ik else 'std'
        if key not in precomputed_labels:
            if use_ik:
                precomputed_labels[key] = adaptive_ikmeans(
                    pts, M, n_init=8, seed=cluster_seed,
                    h_range=h_range, depot=depot)
            else:
                precomputed_labels[key] = std_kmeans(pts, M, n_init=8, seed=cluster_seed)

    t_all = time.time()
    total_jobs = n_trials * len(pipeline_cfgs)
    done_jobs = 0
    for trial in range(n_trials):
        # 每个trial只改变路径规划的随机种子
        plan_seed = base_seed + trial * 17 + 1
        for use_ik, use_ipso, name in pipeline_cfgs:
            t_job = time.time()
            key = 'ik' if use_ik else 'std'
            labels = precomputed_labels[key]
            groups = [[pts[i] for i in range(len(pts)) if labels[i]==k]
                      for k in range(M)]
            Js = []
            paths = []
            histories = []
            for k, tasks in enumerate(groups):
                if not tasks:
                    Js.append(0.); paths.append([]); continue
                if use_ipso:
                    algo = IPSO(tasks, depot, terrain, n_par=n_particles,
                                k_max=plan_iter, seed=plan_seed + k,
                                reserved_paths=paths)
                else:
                    algo = StdPSO(tasks, depot, terrain, n_par=n_particles,
                                  k_max=plan_iter, seed=plan_seed + k,
                                  reserved_paths=paths)
                order, _, hist, _, path = algo.run()
                Js.append(order_to_mission_cost(order, tasks, depot, terrain))
                paths.append(apply_altitude_layer(path, terrain, k))
                if hist:
                    histories.append(np.asarray(hist, dtype=float))

            records[name]['J_max'].append(max(Js))
            records[name]['J_sum'].append(sum(Js))
            records[name]['J_mean'].append(float(np.mean(Js)))
            records[name]['load_imbalance'].append(
                float(np.std(Js) / (np.mean(Js) + 1e-12)))
            sizes = [len(g) for g in groups]
            lbd = min(sizes) / (max(sizes) + 1e-12)
            records[name]['task_imbalance'].append(float(1.0 - lbd))
            conflicts_2d = count_route_conflicts(paths, depot)
            conflicts_3d = count_3d_route_conflicts(paths, depot)
            lengths = [path_length_3d(path) for path in paths]
            times = [length / V_CRUISE for length in lengths]
            runtime = time.time() - t_job
            records[name]['safety_penalty'].append(
                float(conflicts_2d + 5.0 * conflicts_3d))
            records[name]['T_max'].append(float(max(times) if times else 0.0))
            records[name]['T_sum'].append(float(sum(times)))
            records[name]['runtime'].append(float(runtime))
            if histories:
                h = np.vstack(histories)
                records[name]['curve'].append(np.max(h, axis=0))
            raw_rows.append({
                'scene': scene_name,
                'trial': trial + 1,
                'seed': plan_seed,
                'pipeline': name,
                'M': M,
                'J_max': float(max(Js)),
                'J_sum': float(sum(Js)),
                'J_mean': float(np.mean(Js)),
                'T_max_s': float(max(times) if times else 0.0),
                'T_sum_s': float(sum(times)),
                'path_length_sum_m': float(sum(lengths)),
                'path_length_max_m': float(max(lengths) if lengths else 0.0),
                'load_imbalance': float(np.std(Js) / (np.mean(Js) + 1e-12)),
                'task_imbalance': float(1.0 - lbd),
                'crossings_2d': int(conflicts_2d),
                'conflicts_3d': int(conflicts_3d),
                'safety_penalty': float(conflicts_2d + 5.0 * conflicts_3d),
                'runtime_s': float(runtime),
            })
            done_jobs += 1
            if progress_every and (
                trial == 0 or (trial + 1) % progress_every == 0 or done_jobs == total_jobs
            ):
                elapsed = time.time() - t_all
                avg = elapsed / max(done_jobs, 1)
                remain = avg * (total_jobs - done_jobs)
                print(f"      progress {done_jobs:>3}/{total_jobs}: "
                      f"trial {trial+1}/{n_trials}, {name:<22} "
                      f"Jmax={max(Js):.4f}, job={runtime:.1f}s, "
                      f"elapsed={elapsed/60:.1f}min, eta={remain/60:.1f}min",
                      flush=True)

    # 汇总
    agg = {}
    for name, vals in records.items():
        agg[name] = {
            'J_max_mean':  float(np.mean(vals['J_max'])),
            'J_max_std':   float(np.std(vals['J_max'])),
            'J_sum_mean':  float(np.mean(vals['J_sum'])),
            'J_sum_std':   float(np.std(vals['J_sum'])),
            'T_max_mean':  float(np.mean(vals['T_max'])),
            'T_max_std':   float(np.std(vals['T_max'])),
            'T_sum_mean':  float(np.mean(vals['T_sum'])),
            'T_sum_std':   float(np.std(vals['T_sum'])),
            'runtime_mean': float(np.mean(vals['runtime'])),
            'runtime_std': float(np.std(vals['runtime'])),
            'load_imbalance_mean': float(np.mean(vals['load_imbalance'])),
            'load_imbalance_std': float(np.std(vals['load_imbalance'])),
            'task_imbalance_mean': float(np.mean(vals['task_imbalance'])),
            'task_imbalance_std': float(np.std(vals['task_imbalance'])),
            'safety_penalty_mean': float(np.mean(vals['safety_penalty'])),
            'safety_penalty_std': float(np.std(vals['safety_penalty'])),
        }
        if vals['curve']:
            curves = np.vstack(vals['curve'])
            agg[name]['curve_mean'] = np.mean(curves, axis=0)
            agg[name]['curve_std'] = np.std(curves, axis=0)
    return agg, raw_rows

# ──────────────────────────────────────────────
#  可视化
# ──────────────────────────────────────────────
def add_joint_scores(agg):
    """Add a normalized multi-factor Chapter-5 joint score to each pipeline."""
    for metric in JOINT_WEIGHTS:
        denom = max(agg[name].get(metric, 0.0) for name in PIPELINE_NAMES)
        denom = max(float(denom), 1e-12)
        for name in PIPELINE_NAMES:
            agg[name][f'{metric}_norm'] = agg[name].get(metric, 0.0) / denom

    for name in PIPELINE_NAMES:
        agg[name]['J_joint'] = float(sum(
            weight * agg[name][f'{metric}_norm']
            for metric, weight in JOINT_WEIGHTS.items()
        ))


def plot_multi_uav_paths(pts, labels, paths, depot, terrain,
                         M, scene_info, save_path):
    """
    图1：多机路径分配结果（2D等高线）
    每个UAV用不同颜色，直观展示协同巡检
    """
    g  = terrain.shape[0]
    xs = np.linspace(0, WORLD, g)
    ys = np.linspace(0, WORLD, g)
    X, Y = np.meshgrid(xs, ys)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    cf = ax.contourf(X, Y, terrain.T, levels=20, cmap='Greys', alpha=0.40)
    ax.contour(X, Y, terrain.T, levels=8,
               colors='#888888', alpha=0.35, linewidths=0.4)
    plt.colorbar(cf, ax=ax, label='Elevation (m)', shrink=0.8, pad=0.02)

    for k in range(M):
        col = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
        # 路径
        if k < len(paths) and paths[k]:
            px = [p[0] for p in paths[k]]
            py = [p[1] for p in paths[k]]
            ax.plot(px, py, color=col, lw=1.8, zorder=4,
                    label=f'UAV {k+1}')
            if len(px) > 5:
                ax.annotate('', xy=(px[5], py[5]), xytext=(px[0], py[0]),
                            arrowprops=dict(arrowstyle='->',
                                            color=col, lw=1.2))
        # 任务点
        member_pts = [pts[i] for i in range(len(pts)) if labels[i]==k]
        if member_pts:
            ax.scatter([p[0] for p in member_pts],
                       [p[1] for p in member_pts],
                       c=col, s=30, zorder=5,
                       edgecolors='#333333', linewidths=0.4)

    # 起降点
    ax.scatter(depot[0], depot[1], c='white', s=150,
               marker='*', zorder=6, edgecolors='black',
               linewidths=1.3, label='Depot')

    ax.set_xlim(0, WORLD); ax.set_ylim(0, WORLD)
    ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
    ax.set_title(f'Multi-UAV Path Allocation — {scene_info["name"]}'
                 f'\n(N={N_WP}, M={M})', pad=6)
    ax.legend(loc='upper right', framealpha=0.85,
              fontsize=8, edgecolor='#cccccc')
    for sp in ax.spines.values():
        sp.set_edgecolor('#cccccc')

    plt.tight_layout()
    save_figure(fig, save_path)


def plot_3d_real_terrain_paths(pts, labels, paths, depot, terrain,
                               M, scene_info, save_path):
    """3D terrain surface with allocated waypoints and UAV inspection paths."""
    g = terrain.shape[0]
    xs = np.linspace(0, WORLD, g)
    ys = np.linspace(0, WORLD, g)
    X, Y = np.meshgrid(xs, ys)

    fig = plt.figure(figsize=(8.2, 6.2))
    fig.patch.set_facecolor('white')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('white')

    stride = max(1, g // 90)
    surf = ax.plot_surface(
        X[::stride, ::stride], Y[::stride, ::stride],
        terrain.T[::stride, ::stride],
        cmap='gist_earth', linewidth=0, antialiased=True,
        alpha=0.62, shade=True, zorder=1
    )
    fig.colorbar(surf, ax=ax, shrink=0.62, pad=0.08,
                 label='Terrain elevation (m)')
    ax.contour(X, Y, terrain.T, zdir='z', offset=0,
               levels=12, cmap='Greys', linewidths=0.45, alpha=0.45)

    for k in range(M):
        col = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
        visual_lift = 45.0
        member_pts = [pts[i] for i in range(len(pts)) if labels[i]==k]
        if member_pts:
            ax.scatter([p[0] for p in member_pts],
                       [p[1] for p in member_pts],
                       [p[2] + visual_lift for p in member_pts],
                       c=col, s=16, marker='o',
                       edgecolors='#1f2933', linewidths=0.35,
                       alpha=0.95, depthshade=False, zorder=6)
        if k < len(paths) and paths[k]:
            px = [p[0] for p in paths[k]]
            py = [p[1] for p in paths[k]]
            pz = [p[2] + visual_lift for p in paths[k]]
            ax.plot(px, py, pz, color='black', lw=1.9,
                    alpha=0.24, zorder=7)
            ax.plot(px, py, pz, color=col, lw=1.25,
                    alpha=1.0, label=f'UAV {k+1}',
                    zorder=8)
            if len(px) > 5:
                step = max(5, len(px) // 5)
                for idx in range(1, len(px) - 1, step):
                    ax.quiver(px[idx], py[idx], pz[idx],
                              px[idx+1] - px[idx],
                              py[idx+1] - py[idx],
                              pz[idx+1] - pz[idx],
                              length=120.0, normalize=True,
                              arrow_length_ratio=0.35,
                              color=col, linewidth=0.9, zorder=9)

    ax.scatter([depot[0]], [depot[1]], [depot[2] + 20.0],
               c='white', s=150, marker='*',
               edgecolors='black', linewidths=1.2,
               depthshade=False, label='Depot', zorder=8)

    ax.set_xlim(0, WORLD)
    ax.set_ylim(0, WORLD)
    z_top = max(float(np.max(terrain)) + SAFE_H + M * VERTICAL_SEP + 30,
                max((max([p[2] for p in path]) if path else 0)
                    for path in paths) + 25)
    ax.set_zlim(0, z_top)
    ax.set_xlabel('X coordinate (m)', labelpad=8)
    ax.set_ylabel('Y coordinate (m)', labelpad=8)
    ax.set_zlabel('Altitude / elevation (m)', labelpad=8)
    ax.set_title(f'3D Real-Terrain Multi-UAV Inspection Paths\n'
                 f'{scene_info["name"]} (N={N_WP}, M={M})',
                 pad=12)
    ax.view_init(elev=38, azim=-132)
    try:
        ax.set_box_aspect((1, 1, 0.42))
    except Exception:
        pass
    ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98),
              framealpha=0.88, fontsize=8)
    plt.tight_layout()
    save_figure(fig, save_path)


def plot_single_uav_3d_paths(paths, depot, terrain, scene_info, save_prefix):
    """Export one 3D terrain-path figure for each UAV."""
    g = terrain.shape[0]
    stride = max(1, g // 95)
    views = [(36, -122), (38, -55), (34, -168), (42, -92),
             (36, -25), (40, -145), (33, -72)]

    for k, path in enumerate(paths):
        if not path:
            continue
        col = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
        fig = plt.figure(figsize=(7.2, 5.8))
        fig.patch.set_facecolor('white')
        ax = fig.add_subplot(111, projection='3d')
        ax.set_facecolor('white')

        px = np.array([p[0] for p in path])
        py = np.array([p[1] for p in path])
        margin = 120.0
        x_min = max(0.0, float(px.min()) - margin)
        x_max = min(WORLD, float(px.max()) + margin)
        y_min = max(0.0, float(py.min()) - margin)
        y_max = min(WORLD, float(py.max()) + margin)
        if x_max - x_min < 320:
            cx = 0.5 * (x_min + x_max)
            x_min = max(0.0, cx - 160)
            x_max = min(WORLD, cx + 160)
        if y_max - y_min < 320:
            cy = 0.5 * (y_min + y_max)
            y_min = max(0.0, cy - 160)
            y_max = min(WORLD, cy + 160)

        ix0 = max(0, int(x_min / WORLD * (g - 1)))
        ix1 = min(g - 1, int(x_max / WORLD * (g - 1)) + 1)
        iy0 = max(0, int(y_min / WORLD * (g - 1)))
        iy1 = min(g - 1, int(y_max / WORLD * (g - 1)) + 1)
        xs = np.linspace(0, WORLD, g)[ix0:ix1 + 1]
        ys = np.linspace(0, WORLD, g)[iy0:iy1 + 1]
        X, Y = np.meshgrid(xs, ys)
        terrain_crop = terrain[ix0:ix1 + 1, iy0:iy1 + 1]

        surf = ax.plot_surface(
            X[::stride, ::stride], Y[::stride, ::stride],
            terrain_crop.T[::stride, ::stride],
            cmap='gist_earth', linewidth=0, antialiased=True,
            alpha=0.72, shade=True
        )
        ax.contour(X, Y, terrain_crop.T, zdir='z', offset=0,
                   levels=12, colors='#777777', linewidths=0.42, alpha=0.42)

        visual_lift = 12.0
        pz = [p[2] + visual_lift for p in path]
        ax.plot(px.tolist(), py.tolist(), pz, color=col, lw=3.4,
                alpha=1.0, label=f'UAV {k+1} path')
        ax.scatter([px[0]], [py[0]], [pz[0]], c='white', s=95,
                   marker='*', edgecolors='black', linewidths=1.0,
                   depthshade=False, label='Depot')

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        z_top = max(float(np.max(terrain)) + SAFE_H + len(paths) * VERTICAL_SEP + 35,
                    max(pz) + 25)
        ax.set_zlim(0, z_top)
        ax.set_xlabel('X coordinate (m)', labelpad=8)
        ax.set_ylabel('Y coordinate (m)', labelpad=8)
        ax.set_zlabel('Altitude / elevation (m)', labelpad=8)
        ax.set_title(f'UAV {k+1} Inspection Path over Real Terrain\n'
                     f'{scene_info["name"]}',
                     pad=12)
        elev, azim = views[k % len(views)]
        ax.view_init(elev=elev, azim=azim)
        try:
            ax.set_box_aspect((1, 1, 0.45))
        except Exception:
            pass
        fig.colorbar(surf, ax=ax, shrink=0.60, pad=0.08,
                     label='Terrain elevation (m)')
        ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98),
                  framealpha=0.88, fontsize=8)
        plt.tight_layout()
        save_figure(fig, f"{save_prefix}_uav{k+1}_3d_path.png")


def plot_single_uav_relief_paths(paths, depot, terrain, scene_info, save_prefix):
    """Export local hillshade/contour maps for each UAV path."""
    g = terrain.shape[0]
    grid_axis = np.linspace(0, WORLD, g)
    gy, gx = np.gradient(terrain)
    hillshade = 0.55 - 0.45 * gx + 0.25 * gy
    hillshade = (hillshade - hillshade.min()) / (hillshade.max() - hillshade.min() + 1e-9)

    for k, path in enumerate(paths):
        if not path:
            continue
        col = CLUSTER_COLORS[k % len(CLUSTER_COLORS)]
        px = np.array([p[0] for p in path])
        py = np.array([p[1] for p in path])
        margin = 120.0
        x_min = max(0.0, float(px.min()) - margin)
        x_max = min(WORLD, float(px.max()) + margin)
        y_min = max(0.0, float(py.min()) - margin)
        y_max = min(WORLD, float(py.max()) + margin)

        ix0 = max(0, int(x_min / WORLD * (g - 1)))
        ix1 = min(g - 1, int(x_max / WORLD * (g - 1)) + 1)
        iy0 = max(0, int(y_min / WORLD * (g - 1)))
        iy1 = min(g - 1, int(y_max / WORLD * (g - 1)) + 1)
        xs = grid_axis[ix0:ix1 + 1]
        ys = grid_axis[iy0:iy1 + 1]
        X, Y = np.meshgrid(xs, ys)
        terrain_crop = terrain[ix0:ix1 + 1, iy0:iy1 + 1]
        shade_crop = hillshade[ix0:ix1 + 1, iy0:iy1 + 1]

        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        fig.patch.set_facecolor('white')
        ax.imshow(shade_crop.T, extent=[xs.min(), xs.max(), ys.min(), ys.max()],
                  origin='lower', cmap='Greys', alpha=0.42, aspect='equal')
        cf = ax.contourf(X, Y, terrain_crop.T, levels=18,
                         cmap='gist_earth', alpha=0.72)
        ax.contour(X, Y, terrain_crop.T, levels=12,
                   colors='#555555', linewidths=0.45, alpha=0.55)
        ax.plot(px, py, color='white', lw=5.0, alpha=0.95)
        ax.plot(px, py, color='black', lw=3.4, alpha=0.55)
        ax.plot(px, py, color=col, lw=2.6, label=f'UAV {k+1} path')
        ax.scatter([depot[0]], [depot[1]], c='white', s=115,
                   marker='*', edgecolors='black', linewidths=1.0,
                   label='Depot', zorder=5)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel('X coordinate (m)')
        ax.set_ylabel('Y coordinate (m)')
        ax.set_title(f'Local Terrain Relief and UAV {k+1} Path\n'
                     f'{scene_info["name"]}', pad=8)
        ax.legend(loc='upper right', framealpha=0.88, edgecolor='#cccccc')
        polish_axis(ax)
        cbar = fig.colorbar(cf, ax=ax, shrink=0.84, pad=0.02)
        cbar.set_label('Terrain elevation (m)')
        plt.tight_layout()
        save_figure(fig, f"{save_prefix}_uav{k+1}_relief_path.png")


def plot_pipeline_comparison(agg_all_scenes, save_path):
    """
    图2：四条流程在三个场景下的J_max对比
    折线图（x轴=场景复杂度，y轴=目标函数值）
    """
    scene_names = [s['name'] for s in CHAPTER5_SCENES]
    x = np.arange(len(scene_names))

    line_styles = [
        {'color': '#222222', 'ls': '-',  'lw': 2.0, 'marker': 'o', 'ms': 7},
        {'color': '#555555', 'ls': '--', 'lw': 1.5, 'marker': 's', 'ms': 6},
        {'color': '#888888', 'ls': '-.', 'lw': 1.5, 'marker': '^', 'ms': 6},
        {'color': '#AAAAAA', 'ls': ':',  'lw': 1.5, 'marker': 'D', 'ms': 6},
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor('white')

    for ax, metric, title in [
        (ax1, 'J_max_mean', 'Makespan J_max (lower is better)'),
        (ax2, 'J_sum_mean', 'Total Cost J_sum (lower is better)'),
    ]:
        ax.set_facecolor('white')
        for i, pipe_name in enumerate(PIPELINE_NAMES):
            ys   = [agg_all_scenes[si][pipe_name][metric]
                    for si in range(len(CHAPTER5_SCENES))]
            errs = [agg_all_scenes[si][pipe_name][metric.replace('mean','std')]
                    for si in range(len(CHAPTER5_SCENES))]
            st   = line_styles[i]
            ax.errorbar(x, ys, yerr=errs, label=pipe_name,
                        color=st['color'], lw=st['lw'], ls=st['ls'],
                        marker=st['marker'], ms=st['ms'],
                        capsize=3, elinewidth=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels(scene_names, rotation=10, ha='right', fontsize=8)
        ax.set_title(title, pad=5)
        ax.set_ylabel('Objective Value J')
        ax.legend(framealpha=0.85, fontsize=7.5, edgecolor='#cccccc')
        ax.grid(True, alpha=0.2, linestyle='--', color='#aaaaaa')
        for sp in ax.spines.values():
            sp.set_edgecolor('#cccccc')

    fig.suptitle(f'Full-pipeline comparison across three scenes\n'
                 f'({N_TRIALS} trials each)',
                 y=1.02, fontsize=10)
    plt.tight_layout(pad=1.5)
    save_figure(fig, save_path)


def plot_ch5_convergence(agg_all_scenes, save_path):
    """Convergence curves of the four Chapter-5 pipelines."""
    agg = agg_all_scenes[0] if len(agg_all_scenes) == 1 else agg_all_scenes[-1]
    scene_name = CHAPTER5_SCENES[0]['name'] if len(CHAPTER5_SCENES) == 1 else CHAPTER5_SCENES[-1]['name']
    styles = {
        'IK-means + IPSO':    dict(color='#222222', lw=2.4, ls='-'),
        'StdKmeans + IPSO':   dict(color='#666666', lw=1.9, ls='--'),
        'IK-means + StdPSO':  dict(color='#8a8a8a', lw=1.7, ls='-.'),
        'StdKmeans + StdPSO': dict(color='#b0b0b0', lw=1.7, ls=':'),
    }

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    rows = []
    for name in PIPELINE_NAMES:
        if 'curve_mean' not in agg[name]:
            continue
        y = np.asarray(agg[name]['curve_mean'], dtype=float)
        x = np.arange(1, len(y) + 1)
        st = styles[name]
        ax.plot(x, y, label=name, **st)
        rows.append([name] + [f'{v:.6f}' for v in y])
        if 'curve_std' in agg[name]:
            sd = np.asarray(agg[name]['curve_std'], dtype=float)
            ax.fill_between(x, y - sd, y + sd, color=st['color'],
                            alpha=0.08, linewidth=0)

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best planning fitness')
    ax.set_title(f'Convergence Curves of Chapter-5 Pipelines\n{scene_name}',
                 pad=8)
    ax.legend(loc='upper right', framealpha=0.88, edgecolor='#cccccc',
              fontsize=7.5)
    polish_axis(ax)
    save_figure(fig, save_path)

    csv_path = os.path.splitext(save_path)[0] + '.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        max_len = max((len(r) - 1 for r in rows), default=0)
        writer.writerow(['pipeline'] + [f'iter_{i}' for i in range(1, max_len + 1)])
        writer.writerows(rows)
    print(f"  -> {csv_path}")


def plot_ch5_scene_convergence(agg, scene_info, save_path):
    """Save convergence curves immediately after one Chapter-5 scene finishes."""
    styles = {
        'IK-means + IPSO':    dict(color='#222222', lw=2.4, ls='-'),
        'StdKmeans + IPSO':   dict(color='#666666', lw=1.9, ls='--'),
        'IK-means + StdPSO':  dict(color='#8a8a8a', lw=1.7, ls='-.'),
        'StdKmeans + StdPSO': dict(color='#b0b0b0', lw=1.7, ls=':'),
    }
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    rows = []
    for name in PIPELINE_NAMES:
        if 'curve_mean' not in agg[name]:
            continue
        y = np.asarray(agg[name]['curve_mean'], dtype=float)
        x = np.arange(1, len(y) + 1)
        st = styles[name]
        ax.plot(x, y, label=name, **st)
        rows.append([name] + [f'{v:.6f}' for v in y])
        if 'curve_std' in agg[name]:
            sd = np.asarray(agg[name]['curve_std'], dtype=float)
            ax.fill_between(x, y - sd, y + sd, color=st['color'],
                            alpha=0.08, linewidth=0)

    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best planning fitness')
    ax.set_title(f'Convergence Curves of Chapter-5 Pipelines\n{scene_info["name"]}',
                 pad=8)
    ax.legend(loc='upper right', framealpha=0.88, edgecolor='#cccccc',
              fontsize=7.5)
    polish_axis(ax)
    save_figure(fig, save_path)

    csv_path = os.path.splitext(save_path)[0] + '.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        max_len = max((len(r) - 1 for r in rows), default=0)
        writer.writerow(['pipeline'] + [f'iter_{i}' for i in range(1, max_len + 1)])
        writer.writerows(rows)
    print(f"  -> {csv_path}")


def plot_contribution_decomp(agg_all_scenes, save_path):
    """
    图3：消融/贡献分解（每个组件的贡献率）
    以最复杂场景为例，展示改进聚类和改进规划各自的贡献
    """
    # 取最复杂场景（level=3）
    agg = agg_all_scenes[-1]
    scene = CHAPTER5_SCENES[-1]

    base  = agg['StdKmeans + StdPSO']['J_max_mean']   # 全基线
    ik    = agg['IK-means + StdPSO']['J_max_mean']    # 只改聚类
    ipso  = agg['StdKmeans + IPSO']['J_max_mean']     # 只改规划
    full  = agg['IK-means + IPSO']['J_max_mean']      # 完整方案

    # 贡献率
    total_improve = base - full
    ik_contrib    = (base - ik)   / (total_improve + 1e-9) * 100
    ipso_contrib  = (base - ipso) / (total_improve + 1e-9) * 100
    joint_contrib = 100 - ik_contrib - ipso_contrib

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.patch.set_facecolor('white')

    # ── 左：绝对值柱状 ──────────────────────
    ax1.set_facecolor('white')
    names = ['StdKmeans\n+StdPSO', 'IK-means\n+StdPSO',
             'StdKmeans\n+IPSO',   'IK-means\n+IPSO']
    vals  = [base, ik, ipso, full]
    clrs  = ['#AAAAAA', '#888888', '#666666', '#222222']
    bars  = ax1.bar(range(4), vals, color=clrs, width=0.55, alpha=0.88)
    bars[-1].set_edgecolor('black'); bars[-1].set_linewidth(2.0)
    for xi, v in enumerate(vals):
        ax1.text(xi, v*1.02, f'{v:.4f}', ha='center', va='bottom', fontsize=8)
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(names, fontsize=8)
    ax1.set_ylabel('Makespan J_max')
    ax1.set_title('Pipeline ablation comparison')
    ax1.grid(axis='y', alpha=0.2, linestyle='--', color='#aaaaaa')
    for sp in ax1.spines.values(): sp.set_edgecolor('#cccccc')

    # ── 右：贡献率饼图 ──────────────────────
    ax2.set_facecolor('white')
    pie_vals  = [max(ik_contrib, 0),
                 max(ipso_contrib, 0),
                 max(joint_contrib, 0)]
    pie_labels= ['IK-means\nContribution',
                 'IPSO\nContribution',
                 'Joint\nSynergy']
    pie_colors= ['#888888', '#555555', '#CCCCCC']
    wedges, texts, autotexts = ax2.pie(
        pie_vals, labels=pie_labels, colors=pie_colors,
        autopct='%1.1f%%', startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
        textprops={'fontsize': 8}
    )
    for at in autotexts: at.set_fontsize(8)
    ax2.set_title(f'Component Contribution — {scene["name"]}')

    fig.suptitle('Ablation analysis: IK-means vs IPSO contribution',
                 y=1.02, fontsize=10)
    plt.tight_layout(pad=1.5)
    save_figure(fig, save_path)


def plot_summary_table(agg_all_scenes, save_path):
    """
    图4：跨场景综合表格图（热力图风格）
    行=流程，列=场景，颜色=J_max归一化后的好坏
    """
    scene_labels = [s['name'] for s in CHAPTER5_SCENES]

    mat = np.zeros((len(PIPELINE_NAMES), len(CHAPTER5_SCENES)))
    for si in range(len(CHAPTER5_SCENES)):
        for pi, name in enumerate(PIPELINE_NAMES):
            mat[pi, si] = agg_all_scenes[si][name]['J_max_mean']

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    im = ax.imshow(mat, cmap='Greys', aspect='auto')
    plt.colorbar(im, ax=ax, label='J_max', shrink=0.8)

    ax.set_xticks(range(len(CHAPTER5_SCENES)))
    ax.set_xticklabels(scene_labels, fontsize=8.5)
    ax.set_yticks(range(len(PIPELINE_NAMES)))
    ax.set_yticklabels(PIPELINE_NAMES, fontsize=8.5)

    for i in range(len(PIPELINE_NAMES)):
        for j in range(len(CHAPTER5_SCENES)):
            v = mat[i, j]
            col = 'white' if v > mat.max() * 0.6 else '#222222'
            ax.text(j, i, f'{v:.4f}', ha='center', va='center',
                    fontsize=8, color=col)

    ax.set_title(f'Performance Heatmap — J_max across Scenes\n'
                 f'({N_TRIALS} trials, darker = higher cost)',
                 pad=6)
    for sp in ax.spines.values(): sp.set_edgecolor('#cccccc')

    plt.tight_layout()
    save_figure(fig, save_path)


# ──────────────────────────────────────────────
#  主流程
# ──────────────────────────────────────────────
def export_ch5_pipeline_table(agg_all_scenes, save_path):
    """Export a compact thesis-style pipeline comparison table and CSV."""
    n_scenes = len(CHAPTER5_SCENES)
    csv_path = os.path.splitext(save_path)[0] + '.csv'

    if n_scenes == 1:
        scene = CHAPTER5_SCENES[0]
        agg = agg_all_scenes[0]
        baseline = agg['StdKmeans + StdPSO']['J_joint']
        ordered = sorted(PIPELINE_NAMES, key=lambda p: agg[p]['J_joint'])
        rank_map = {name: i + 1 for i, name in enumerate(ordered)}
        rows = []
        csv_rows = []
        for pipe in PIPELINE_NAMES:
            v = agg[pipe]
            improve = (baseline - v['J_joint']) / max(baseline, 1e-12) * 100.0
            rows.append([
                pipe,
                f"{v['J_joint']:.4f}",
                f"{v['J_max_mean']:.4f} +/- {v['J_max_std']:.4f}",
                f"{v['J_sum_mean']:.4f} +/- {v['J_sum_std']:.4f}",
                f"{v['safety_penalty_mean']:.1f}",
                f"{improve:.1f}%",
                str(rank_map[pipe]),
            ])
            csv_rows.append([
                scene['name'], pipe,
                v['J_joint'],
                v['J_max_mean'], v['J_max_std'],
                v['J_sum_mean'], v['J_sum_std'],
                v['safety_penalty_mean'], v['safety_penalty_std'],
                improve, rank_map[pipe],
            ])
        columns = ['Pipeline', 'Jjoint', 'Jmax (mean +/- std)',
                   'Jsum (mean +/- std)', 'Safety\npen.',
                   'Improvement', 'Rank']
        title = f'Full-Pipeline Performance on {scene["name"]}'
        fig_w = 13.2
    else:
        rows = []
        csv_rows = []
        scene_cols = [s['name'] for s in CHAPTER5_SCENES]
        avg_scores = {}
        avg_improvements = {}
        for pipe in PIPELINE_NAMES:
            vals = []
            improvements = []
            row = [pipe]
            for si, scene in enumerate(CHAPTER5_SCENES):
                v = agg_all_scenes[si][pipe]
                baseline = agg_all_scenes[si]['StdKmeans + StdPSO']['J_max_mean']
                improve = (baseline - v['J_max_mean']) / max(baseline, 1e-12) * 100.0
                vals.append(v['J_max_mean'])
                improvements.append(improve)
                row.append(f"{v['J_max_mean']:.4f} +/- {v['J_max_std']:.4f}")
                csv_rows.append([
                    scene['name'], pipe,
                    v['J_max_mean'], v['J_max_std'],
                    v['J_sum_mean'], v['J_sum_std'],
                    improve,
                ])
            avg_scores[pipe] = float(np.mean(vals))
            avg_improvements[pipe] = float(np.mean(improvements))
            row.extend([f"{avg_scores[pipe]:.4f}", f"{avg_improvements[pipe]:.1f}%"])
            rows.append(row)

        ordered = sorted(PIPELINE_NAMES, key=lambda p: avg_scores[p])
        rank_map = {name: i + 1 for i, name in enumerate(ordered)}
        for row in rows:
            row.append(str(rank_map[row[0]]))
        columns = ['Pipeline'] + [f'{name}\nJmax' for name in scene_cols] + [
            'Average\nJmax', 'Average\nImprovement', 'Rank'
        ]
        title = 'Full-Pipeline Comparison across Validation Scenes'
        fig_w = 12.8

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        if n_scenes == 1:
            w.writerow(['scene', 'pipeline', 'J_joint',
                        'J_max_mean', 'J_max_std',
                        'J_sum_mean', 'J_sum_std',
                        'load_imbalance_mean', 'load_imbalance_std',
                        'task_imbalance_mean', 'task_imbalance_std',
                        'safety_penalty_mean', 'safety_penalty_std',
                        'J_joint_improvement_vs_baseline_percent', 'rank'])
        else:
            w.writerow(['scene', 'pipeline', 'J_max_mean', 'J_max_std',
                        'J_sum_mean', 'J_sum_std',
                        'J_max_improvement_vs_baseline_percent'])
        w.writerows(csv_rows)
    print(f"  -> {csv_path}")

    fig_h = 2.15 + 0.28 * len(rows)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor('white')
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center',
                     colLoc='center', bbox=[0.0, 0.22, 1.0, 0.58])
    table.auto_set_font_size(False)
    table.set_fontsize(8.0 if n_scenes == 1 else 7.4)
    table.scale(1.0, 1.28)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#6f7782')
        cell.set_linewidth(0.45)
        if r == 0:
            cell.set_facecolor('#E6EBF0')
            cell.set_text_props(weight='bold', color='#1f2933')
        elif rows[r-1][1] == 'IK-means + IPSO':
            cell.set_facecolor('#EEF6F1')
            cell.set_text_props(weight='bold')
        elif rows[r-1][0] == 'IK-means + IPSO':
            cell.set_facecolor('#EEF6F1')
            cell.set_text_props(weight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#F8FAFC')
        else:
            cell.set_facecolor('white')
    ax.set_title(title, fontsize=10.5, fontweight='bold', pad=4)
    ax.text(0.0, 0.08,
            'Note: lower Jmax and Jsum indicate better performance; improvement is computed against StdKmeans + StdPSO.',
            transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color='#4b5563')
    plt.tight_layout(pad=0.8)
    save_figure(fig, save_path)


def export_ch5_raw_trials(raw_rows, save_path):
    """Save per-trial raw Chapter-5 results for later table/figure editing."""
    if not raw_rows:
        return
    fields = ['scene', 'trial', 'seed', 'pipeline', 'M',
              'J_max', 'J_sum', 'J_mean',
              'T_max_s', 'T_sum_s',
              'path_length_sum_m', 'path_length_max_m',
              'load_imbalance', 'task_imbalance',
              'crossings_2d', 'conflicts_3d', 'safety_penalty',
              'runtime_s']
    with open(save_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(raw_rows)
    print(f"  -> {save_path}")


def export_ch5_pipeline_table(agg_all_scenes, save_path):
    """Export thesis-style Chapter-5 metrics without an extra joint score."""
    csv_path = os.path.splitext(save_path)[0] + '.csv'
    rows = []
    csv_rows = []
    avg_scores = {}
    avg_tmax = {}
    for pipe in PIPELINE_NAMES:
        vals = []
        times = []
        improvements = []
        row = [pipe]
        for si, scene in enumerate(CHAPTER5_SCENES):
            v = agg_all_scenes[si][pipe]
            baseline = agg_all_scenes[si]['StdKmeans + StdPSO']['J_max_mean']
            improve = (baseline - v['J_max_mean']) / max(baseline, 1e-12) * 100.0
            vals.append(v['J_max_mean'])
            times.append(v['T_max_mean'])
            improvements.append(improve)
            row.append(f"{v['J_max_mean']:.4f}")
            csv_rows.append([
                scene['name'], pipe,
                v['J_max_mean'], v['J_max_std'],
                v['J_sum_mean'], v['J_sum_std'],
                v['T_max_mean'], v['T_max_std'],
                v['runtime_mean'], v['runtime_std'],
                v['safety_penalty_mean'], v['safety_penalty_std'],
                improve,
            ])
        avg_scores[pipe] = float(np.mean(vals))
        avg_tmax[pipe] = float(np.mean(times))
        row.extend([f"{avg_scores[pipe]:.4f}",
                    f"{avg_tmax[pipe]:.1f}",
                    f"{float(np.mean(improvements)):.1f}%"])
        rows.append(row)

    ordered = sorted(PIPELINE_NAMES, key=lambda p: avg_scores[p])
    rank_map = {name: i + 1 for i, name in enumerate(ordered)}
    for row in rows:
        row.append(str(rank_map[row[0]]))

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['scene', 'pipeline',
                    'J_max_mean', 'J_max_std',
                    'J_sum_mean', 'J_sum_std',
                    'T_max_mean_s', 'T_max_std_s',
                    'runtime_mean_s', 'runtime_std_s',
                    'safety_penalty_mean', 'safety_penalty_std',
                    'J_max_improvement_vs_baseline_percent'])
        w.writerows(csv_rows)
    print(f"  -> {csv_path}")

    scene_cols = [s['name'] for s in CHAPTER5_SCENES]
    columns = ['Pipeline'] + [f'{name}\nJmax' for name in scene_cols] + [
        'Average\nJmax', 'Average\nTmax (s)', 'Average\nImprovement', 'Rank'
    ]
    fig_w = max(10.8, 6.6 + 1.45 * len(scene_cols))
    fig_h = 2.2 + 0.32 * len(rows)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor('white')
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center',
                     colLoc='center', bbox=[0.0, 0.24, 1.0, 0.58])
    table.auto_set_font_size(False)
    table.set_fontsize(7.4)
    table.scale(1.0, 1.28)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#6f7782')
        cell.set_linewidth(0.45)
        if r == 0:
            cell.set_facecolor('#E6EBF0')
            cell.set_text_props(weight='bold', color='#1f2933')
        elif rows[r-1][0] == 'IK-means + IPSO':
            cell.set_facecolor('#EEF6F1')
            cell.set_text_props(weight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#F8FAFC')
        else:
            cell.set_facecolor('white')
    ax.set_title('Full-Pipeline Comparison across Validation Scenes',
                 fontsize=10.5, fontweight='bold', pad=4)
    ax.text(0.0, 0.09,
            'Note: lower Jmax and Tmax indicate a lower maximum single-UAV mission burden; improvement is computed against StdKmeans + StdPSO.',
            transform=ax.transAxes, ha='left', va='top',
            fontsize=7.5, color='#4b5563')
    plt.tight_layout(pad=0.8)
    save_figure(fig, save_path)


def export_ch5_safety_table(safety_records, save_path):
    """Export route deconfliction and collision-check results."""
    if not safety_records:
        return
    rows = []
    for rec in safety_records:
        rows.append([
            rec['scene'],
            str(rec['M']),
            str(rec['crossings_2d']),
            str(rec['conflicts_3d']),
            'Feasible' if rec['conflicts_3d'] == 0 else 'Check required',
        ])

    csv_path = os.path.splitext(save_path)[0] + '.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['scene', 'uav_number', 'inter_uav_2d_crossings',
                    'inter_uav_3d_collision_conflicts', 'status'])
        for rec, row in zip(safety_records, rows):
            w.writerow([rec['scene'], rec['M'], rec['crossings_2d'],
                        rec['conflicts_3d'], row[-1]])
    print(f"  -> {csv_path}")

    columns = ['Scene', 'M', '2D crossings', '3D conflicts', 'Status']
    fig, ax = plt.subplots(figsize=(8.8, 1.8 + 0.38 * len(rows)))
    fig.patch.set_facecolor('white')
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center',
                     colLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.25)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#7f8790')
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor('#E9EEF3')
            cell.set_text_props(weight='bold', color='#1f2933')
        elif rows[r-1][3] == '0':
            cell.set_facecolor('#EEF6F1')
        elif r % 2 == 0:
            cell.set_facecolor('#F8FAFC')
        else:
            cell.set_facecolor('white')
    ax.set_title('Multi-UAV Route Deconfliction Check',
                 fontsize=10.5, fontweight='bold', pad=12)
    plt.tight_layout()
    save_figure(fig, save_path)


def main():
    global N_TRIALS, OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', type=int, default=N_TRIALS)
    parser.add_argument('--seed',   type=int, default=42)
    parser.add_argument('--tif', type=str, nargs='+', default=None,
                        help='one or more real DEM GeoTIFF/TIF files for Chapter 5 joint validation')
    parser.add_argument('--tif-hmax', type=float, default=1300.,
                        help='height normalization max for imported real terrain')
    parser.add_argument('--pso-iter', type=int, default=90,
                        help='iterations for per-UAV path planning')
    parser.add_argument('--particles', type=int, default=40,
                        help='number of particles used by IPSO/StdPSO')
    parser.add_argument('--progress-every', type=int, default=1,
                        help='print progress every N trials; set 0 to disable')
    parser.add_argument('--max-scenes', type=int, default=None,
                        help='optional debug limit for the number of scenes to run')
    parser.add_argument('--skip-visuals', action='store_true',
                        help='skip per-pipeline route plotting for long formal runs')
    parser.add_argument('--out-dir', type=str, default=None,
                        help='optional output directory; prevents overwriting formal results')
    args = parser.parse_args()

    N_TRIALS = args.trials
    if args.out_dir:
        OUT_DIR = os.path.abspath(args.out_dir)

    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Step 3: Joint Multi-UAV Experiment (Chapter 5)")
    print(f"  N={N_WP}  M={M_MIN}~{M_MAX}  Trials={args.trials}")
    print("=" * 60)

    global CHAPTER5_SCENES
    if args.tif:
        CHAPTER5_SCENES = []
        for idx, tif_path in enumerate(args.tif, start=1):
            base = os.path.splitext(os.path.basename(tif_path))[0]
            tag = ''.join(ch.lower() if ch.isalnum() else '_' for ch in base).strip('_')
            CHAPTER5_SCENES.append({
                'level': idx,
                'tag': tag or f'real_terrain_{idx}',
                'display_id': f'Real-{idx}',
                'name': base,
                'octaves': 0,
                'h_max': args.tif_hmax,
                'scale': 0,
                'seed': args.seed,
                'tif': tif_path,
            })
    else:
        print('  [Note] No --tif supplied; using built-in simulated scenes for debugging only.')
    if args.max_scenes is not None:
        CHAPTER5_SCENES = CHAPTER5_SCENES[:max(1, args.max_scenes)]

    agg_all_scenes = []
    safety_records = []
    raw_rows_all = []

    for scene in CHAPTER5_SCENES:
        scene_id = scene.get('display_id') or f"C{scene['level']}"
        scene_tag = scene.get('tag') or f"C{scene['level']}"
        print(f"\n  [{scene_id}] {scene['name']}  H_max={scene['h_max']}m")

        # 1. 地形 + 任务点
        if scene.get('tif'):
            terrain = try_load_tif(scene['tif'], h_max=scene['h_max'])
        else:
            terrain = make_terrain(octaves=scene['octaves'],
                                   h_max=scene['h_max'],
                                   scale=scene['scale'],
                                   seed=scene['seed'])
        pts   = make_waypoints(terrain, seed=args.seed)
        depot = make_depot(terrain)
        h_range = point_height_range(pts)
        M, k_records = select_best_M(pts, seed=args.seed, h_range=h_range,
                                     depot=depot, return_records=True)
        export_k_selection_records(
            k_records, scene,
            os.path.join(OUT_DIR, f"ch5_{scene_tag}_fleet_size_selection")
        )
        print(f"    M* = {M},  {len(pts)} waypoints")

        # 2. 多trial统计（四条流程）
        print(f"    Running {args.trials} trials × 4 pipelines ...")
        agg, raw_rows = run_all_trials(pts, depot, terrain, M,
                                       n_trials=args.trials,
                                       base_seed=args.seed,
                                       plan_iter=args.pso_iter,
                                       n_particles=args.particles,
                                       progress_every=args.progress_every,
                                       scene_name=scene['name'])
        raw_rows_all.extend(raw_rows)
        export_ch5_raw_trials(
            raw_rows,
            os.path.join(OUT_DIR, f"ch5_{scene_tag}_raw_trials.csv")
        )
        plot_ch5_scene_convergence(
            agg, scene,
            os.path.join(OUT_DIR, f"ch5_{scene_tag}_convergence.png")
        )
        main_rows = [r for r in raw_rows if r['pipeline'] == 'IK-means + IPSO']
        if args.skip_visuals and main_rows:
            safety_records.append({
                'scene': scene['name'],
                'M': M,
                'crossings_2d': int(round(float(np.mean([r['crossings_2d'] for r in main_rows])))),
                'conflicts_3d': int(round(float(np.mean([r['conflicts_3d'] for r in main_rows])))),
            })
        for pipe_name, v in agg.items():
            print(f"      {pipe_name:<24}: "
                  f"J_max={v['J_max_mean']:.4f}±{v['J_max_std']:.4f}")
        agg_all_scenes.append(agg)

        if args.skip_visuals:
            print("    Skipping per-pipeline route visualisation for this formal run.")
            continue

        # 3. 四条流程各自生成路径图
        print("    Generating path visualisation for all 4 pipelines ...")

        PIPELINE_VIS = [
            ('IK-means + IPSO',      True,  True),
            ('StdKmeans + IPSO',     False, True),
            ('IK-means + StdPSO',    True,  False),
            ('StdKmeans + StdPSO',   False, False),
        ]
        # 文件名友好标签
        PIPELINE_TAGS = {
            'IK-means + IPSO':    'ikmeans_ipso',
            'StdKmeans + IPSO':   'stdkmeans_ipso',
            'IK-means + StdPSO':  'ikmeans_stdpso',
            'StdKmeans + StdPSO': 'stdkmeans_stdpso',
        }

        for pipe_name, use_ik, use_ipso in PIPELINE_VIS:
            print(f"      [{pipe_name}] ...")
            # 聚类
            if use_ik:
                labels_vis = adaptive_ikmeans(pts, M, n_init=8, seed=args.seed,
                                              h_range=h_range, depot=depot)
            else:
                labels_vis = std_kmeans(pts, M, n_init=8, seed=args.seed)
            groups_vis = [[pts[i] for i in range(len(pts)) if labels_vis[i]==k]
                          for k in range(M)]
            # 路径规划
            paths_vis = []
            for k, tasks in enumerate(groups_vis):
                if not tasks:
                    paths_vis.append([]); continue
                if use_ipso:
                    algo = IPSO(tasks, depot, terrain,
                                n_par=args.particles, k_max=args.pso_iter,
                                seed=args.seed)
                else:
                    algo = StdPSO(tasks, depot, terrain,
                                  n_par=args.particles, k_max=args.pso_iter,
                                  seed=args.seed)
                _, _, _, _, path = algo.run()
                paths_vis.append(apply_altitude_layer(path, terrain, k))

            # 冲突统计（仅对本流程的最优pipeline记录safety）
            if pipe_name == 'IK-means + IPSO':
                conflicts_2d = count_route_conflicts(paths_vis, depot)
                conflicts_3d = count_3d_route_conflicts(paths_vis, depot)
                print(f"    Inter-UAV 2D crossings: {conflicts_2d}")
                print(f"    Inter-UAV 3D conflicts: {conflicts_3d}")
                safety_records.append({
                    'scene': scene['name'],
                    'M': M,
                    'crossings_2d': conflicts_2d,
                    'conflicts_3d': conflicts_3d,
                })

            # 构造带流程名称的 scene_info 用于图标题
            scene_vis = dict(scene)
            scene_vis['name'] = f"{scene['name']} — {pipe_name}"

            ptag = PIPELINE_TAGS[pipe_name]
            prefix = os.path.join(OUT_DIR, f"ch5_{scene_tag}_{ptag}")
            plot_multi_uav_paths(pts, labels_vis, paths_vis, depot, terrain,
                                 M, scene_vis, f"{prefix}_paths.png")
            plot_3d_real_terrain_paths(pts, labels_vis, paths_vis, depot, terrain,
                                       M, scene_vis, f"{prefix}_3d_paths.png")


    # 4. 跨场景汇总图
    print("\n  Generating cross-scene summary figures ...")
    plot_pipeline_comparison(agg_all_scenes,
                             os.path.join(OUT_DIR, 'ch5_pipeline_comparison.png'))
    plot_ch5_convergence(agg_all_scenes,
                         os.path.join(OUT_DIR, 'ch5_convergence.png'))
    export_ch5_pipeline_table(agg_all_scenes,
                              os.path.join(OUT_DIR, 'ch5_pipeline_table.png'))
    export_ch5_raw_trials(raw_rows_all,
                          os.path.join(OUT_DIR, 'ch5_all_raw_trials.csv'))
    export_ch5_safety_table(safety_records,
                            os.path.join(OUT_DIR, 'ch5_safety_table.png'))

    # 5. 打印汇总表
    print("\n" + "=" * 70)
    print("  SUMMARY TABLE — J_max (mean ± std)")
    print("=" * 70)
    print(f"  {'Pipeline':<26}", end='')
    for s in CHAPTER5_SCENES:
        print(f"  {s['name']:<30}", end='')
    print()
    print("-" * 70)
    for pipe_name in PIPELINE_NAMES:
        print(f"  {pipe_name:<26}", end='')
        for si in range(len(CHAPTER5_SCENES)):
            v = agg_all_scenes[si][pipe_name]
            print(f"  Jmax={v['J_max_mean']:.4f}, Tmax={v['T_max_mean']:.1f}s  ", end='')
        print()

    print(f"\n  Figures saved → {OUT_DIR}/")
    print("  Done.\n")


if __name__ == '__main__':
    main()
