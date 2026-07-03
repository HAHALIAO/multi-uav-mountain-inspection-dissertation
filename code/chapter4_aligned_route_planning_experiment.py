"""
step2_path_planning.py — Chapter 4 实验
=========================================
单架无人机路径规划（IPSO vs 基线算法）

设计原则（参考 Guopeng et al. 2020 ICISCE）：
  - 地形：简化高斯山包模型，直观清晰
  - 单机：排除多机协同干扰，专注算法本身
  - 对比：IPSO / StdPSO
  - 图表：3D路径对比 + 收敛曲线（与参考文献图(a)(b)(e)(f)对应）

地形层级（单机，与Chapter 3/5高差一致）：
  S1: Gentle     — 200m 高差，1km×1km 局部场景
  S2: Rolling    — 500m 高差，1km×1km 局部场景
  S3: Rugged     — 800m 高差，1km×1km 局部场景

运行：
  python step2_path_planning.py
  python step2_path_planning.py --level 2   # 只运行S2
"""

import os, math, time, random, json, csv, argparse, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
#  参数（单机，小场景）
# ──────────────────────────────────────────────
WORLD   = 1000.0   # global coordinate frame aligned with Chapters 3 and 5
LOCAL_SIZE = 600.0 # single-UAV local planning window inside the global scene
GRID    = 80       # DEM 分辨率（单机场景可小一点）
N_WP    = 30       # 单机任务点（对应任务分配后的一组局部任务）
TASK_MARGIN = 50.0 # 任务点与局部场景边界的最小距离
MIN_SEP = 55.0     # 局部任务点之间的最小水平间距
SAFE_H  = 30.0     # 最小安全高度 (m)
V_CRUISE= 12.0     # 巡航速度 (m/s)
BATTERY = 1_200_000.  # 电池容量 (J)，约333Wh，单机适中
T_REF   = 1200.    # 时间归一化参考 (s)

# 目标函数权重
W_PATH  = 0.65     # 路径长度
W_ALT   = 0.15     # 高度稳定性（对标文献J_height）
W_TURN  = 0.20     # 转向代价（对标文献J_turn）

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, 'figures_chapter4_aligned_final')

# 算法颜色（灰度系）
ALGO_STYLES = {
    'IPSO':   {'color': '#1B4D3E', 'ls': '-',  'lw': 2.2, 'marker': 'o'},
    'StdPSO': {'color': '#7A4D00', 'ls': '--', 'lw': 1.7, 'marker': 's'},
    'GA':     {'color': '#4B4E6D', 'ls': '-.', 'lw': 1.8, 'marker': '^'},
}

plt.rcParams.update({
    'font.family':     'serif',
    'font.serif':      ['Times New Roman', 'DejaVu Serif'],
    'font.size':       9,
    'axes.titlesize':  10,
    'axes.titleweight': 'bold',
    'axes.labelsize':  9,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'savefig.dpi':     300,
    'savefig.format':  'png',
    'axes.unicode_minus': False,
})

def save_figure(fig, save_path):
    """Save publication-ready raster and vector copies."""
    png_path = save_path
    pdf_path = os.path.splitext(save_path)[0] + '.pdf'
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  -> {png_path}")
    print(f"  -> {pdf_path}")

def polish_axis(ax, grid_axis='both'):
    ax.set_facecolor('white')
    ax.grid(True, axis=grid_axis, alpha=0.22, linestyle='--', linewidth=0.5, color='#9aa0a6')
    for spine in ax.spines.values():
        spine.set_color('#8a8f98')
        spine.set_linewidth(0.8)
    ax.tick_params(direction='out', length=3, width=0.8, colors='#2f3437')


# ──────────────────────────────────────────────
#  地形：高斯山包模型（参考文献式(2)）
# ──────────────────────────────────────────────
def make_gaussian_terrain(n_peaks=5, h_max=300., seed=42,
                          width_min=90., width_max=220.,
                          smooth_sigma=1.5, ridge_amp=0.0):
    """
    高斯山包叠加模型（对标参考文献 Fig.1）
    每个山峰用高斯函数模拟，叠加后归一化
    比 Perlin 噪声更直观，适合算法验证
    """
    rng  = np.random.RandomState(seed)
    grid = np.zeros((GRID, GRID))
    xs   = np.linspace(0, WORLD, GRID)
    ys   = np.linspace(0, WORLD, GRID)
    X, Y = np.meshgrid(xs, ys, indexing='ij')

    for _ in range(n_peaks):
        cx = rng.uniform(WORLD * 0.2, WORLD * 0.8)
        cy = rng.uniform(WORLD * 0.2, WORLD * 0.8)
        h  = rng.uniform(0.5, 1.0)
        ax = rng.uniform(width_min, width_max)  # x方向宽度
        ay = rng.uniform(width_min, width_max)  # y方向宽度
        grid += h * np.exp(-((X - cx)**2 / ax**2 + (Y - cy)**2 / ay**2))

    if ridge_amp > 0:
        ridge = (np.sin(X / 55.0 + seed * 0.03)
                 + 0.7 * np.cos(Y / 42.0 + seed * 0.05)
                 + 0.45 * np.sin((X + Y) / 70.0))
        grid += ridge_amp * ridge

    # 平滑一下
    grid = gaussian_filter(grid, sigma=smooth_sigma)
    mn, mx = grid.min(), grid.max()
    return (grid - mn) / (mx - mn + 1e-9) * h_max

# 单机场景地形层级


SINGLE_UAV_SCENES = [
    {'level': 1, 'name': 'S1 Gentle Hill',
     'n_peaks': 4, 'h_max': 200, 'seed': 42,
     'width_min': 150, 'width_max': 260, 'smooth_sigma': 2.2, 'ridge_amp': 0.00},
    {'level': 2, 'name': 'S2 Rolling Mountain',
     'n_peaks': 6, 'h_max': 500, 'seed': 77,
     'width_min': 110, 'width_max': 200, 'smooth_sigma': 1.4, 'ridge_amp': 0.06},
    {'level': 3, 'name': 'S3 Rugged Alpine',
     'n_peaks': 10, 'h_max': 800, 'seed': 123,
     'width_min': 70,  'width_max': 150, 'smooth_sigma': 0.8, 'ridge_amp': 0.16},
]

def get_height(x, y, terrain):
    g  = terrain.shape[0]
    xi = min(max(x / WORLD * (g - 1), 0), g - 2)
    yi = min(max(y / WORLD * (g - 1), 0), g - 2)
    x0, y0 = int(xi), int(yi)
    dx, dy  = xi - x0, yi - y0
    return (terrain[x0, y0]   * (1-dx) * (1-dy) +
            terrain[x0+1, y0] * dx     * (1-dy) +
            terrain[x0, y0+1] * (1-dx) * dy     +
            terrain[x0+1, y0+1] * dx   * dy)

def make_single_uav_waypoints(terrain, seed=42):
    """生成单机任务点（N_WP个，随机均匀分布）"""
    rng = np.random.RandomState(seed)
    pts = []
    local_min = (WORLD - LOCAL_SIZE) / 2.0 + TASK_MARGIN
    local_max = (WORLD + LOCAL_SIZE) / 2.0 - TASK_MARGIN
    while len(pts) < N_WP:
        x = rng.uniform(local_min, local_max)
        y = rng.uniform(local_min, local_max)
        if any(math.hypot(x-p[0], y-p[1]) < MIN_SEP for p in pts):
            continue
        tz = get_height(x, y, terrain)
        pts.append((round(x, 1), round(y, 1), round(tz + SAFE_H, 1)))
    return pts

def make_depot_center(terrain):
    cx, cy = WORLD / 2, WORLD / 2
    tz = get_height(cx, cy, terrain)
    return (cx, cy, tz + SAFE_H + 10.0)

# ──────────────────────────────────────────────
#  路径工具
# ──────────────────────────────────────────────
def terrain_follow(p1, p2, terrain, n=10):
    """线性插值 + 地形抬升，保证安全高度"""
    pts_out = []
    for t in np.linspace(0, 1, n + 1):
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        z = p1[2] + t * (p2[2] - p1[2])
        z = max(z, get_height(x, y, terrain) + SAFE_H)
        pts_out.append((x, y, z))
    return pts_out

def bspline_smooth(raw_pts, n_out=60):
    """B样条平滑路径（减少急转弯）"""
    if len(raw_pts) < 4:
        return raw_pts
    xs = np.array([p[0] for p in raw_pts])
    ys = np.array([p[1] for p in raw_pts])
    zs = np.array([p[2] for p in raw_pts])
    try:
        tck, _ = splprep([xs, ys, zs], s=len(raw_pts) * 5., k=3)
        xn, yn, zn = splev(np.linspace(0, 1, n_out), tck)
        return list(zip(xn, yn, zn))
    except Exception:
        return raw_pts

def build_path(order, tasks, depot, terrain):
    """访问顺序 → 平滑三维路径"""
    stops = [depot] + [tasks[i] for i in order] + [depot]
    raw   = []
    for i in range(len(stops) - 1):
        seg = terrain_follow(stops[i], stops[i+1], terrain)
        raw.extend(seg if i == 0 else seg[1:])
    sm = bspline_smooth(raw, n_out=max(60, len(raw) * 2))
    # 再次保证安全高度
    result = []
    for x, y, z in sm:
        z = max(float(z), get_height(float(x), float(y), terrain) + SAFE_H)
        result.append((float(x), float(y), z))
    return result

# ──────────────────────────────────────────────
#  目标函数（对标参考文献三项代价）
# ──────────────────────────────────────────────
def path_length(path):
    """路径总长度 (m)"""
    return sum(
        math.sqrt(sum((path[i+1][j] - path[i][j])**2 for j in range(3)))
        for i in range(len(path) - 1)
    )

def path_height_std(path):
    """飞行高度标准差（对标文献 J_height）"""
    zs = [p[2] for p in path]
    return float(np.std(zs))

def path_turn_cost(path):
    """转向代价 = 方向变化累积（对标文献 J_turn）"""
    if len(path) < 3:
        return 0.
    cost = 0.
    for i in range(1, len(path) - 1):
        v1 = np.array(path[i])   - np.array(path[i-1])
        v2 = np.array(path[i+1]) - np.array(path[i])
        n1 = np.linalg.norm(v1) + 1e-9
        n2 = np.linalg.norm(v2) + 1e-9
        cos_a = np.dot(v1, v2) / (n1 * n2)
        cos_a = min(max(cos_a, -1.), 1.)
        cost += 1. - cos_a   # 转角越大代价越高
    return cost / (len(path) - 2)

def path_curvature(path):
    """平均路径曲率κ（越小越平滑）"""
    if len(path) < 3:
        return 0.
    a  = np.array(path)
    d1 = np.diff(a, axis=0)
    d2 = np.diff(d1, axis=0)
    cross = np.linalg.norm(np.cross(d2, d1[:-1]), axis=1)
    denom = np.linalg.norm(d1[:-1], axis=1)**3 + 1e-10
    return float(np.mean(cross / denom))

def unified_cost(path):
    """
    统一目标函数（三项加权，对标参考文献式(3)）：
    J = w1*J_path + w2*J_height + w3*J_turn
    归一化后加权，使各项量纲一致
    """
    L   = path_length(path)
    H   = path_height_std(path)
    T   = path_turn_cost(path)
    # 简单归一化（除以参考量级）
    j_path   = L / (WORLD * N_WP)
    j_height = H / 50.0
    j_turn   = T
    return W_PATH * j_path + W_ALT * j_height + W_TURN * j_turn

_SEGMENT_COST_CACHE = {}
FITNESS_EVAL_COUNT = 0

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

def order_to_cost(order, tasks, depot, terrain):
    """Fast objective evaluation using cached terrain-following segment costs."""
    global FITNESS_EVAL_COUNT
    FITNESS_EVAL_COUNT += 1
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
    return (W_PATH * j_path + W_ALT * j_height + W_TURN * j_turn
            + 2.50 * route_crossing_penalty(order, tasks, depot))

# ──────────────────────────────────────────────
#  Lévy 飞行
# ──────────────────────────────────────────────
def levy_step(n, beta=1.5, rng=None):
    """Mantegna 算法生成 Lévy 步长"""
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    rng = rng if rng is not None else np.random
    u = rng.normal(0, sigma, n)
    v = rng.normal(0, 1, n)
    return u / (np.abs(v) ** (1 / beta))

# ──────────────────────────────────────────────
#  算法 1：IPSO
# ──────────────────────────────────────────────
class IPSO:
    """
    改进粒子群优化（连续值编码，与 StdPSO 框架统一）

    三项改进（各对应一个核心问题）：
      1. Logistic 混沌初始化 → 解决早熟收敛
         混沌序列遍历性保证初始粒子均匀分布，避免随机初始化的聚集现象
      2. 线性递减惯性权重 w(k) → 解决平台期迭代停滞
         早期大权重全局探索，后期小权重局部开发，动态平衡探索-开发
      3. 周期性 2-opt 局部搜索 → 强化平台期跳出能力
         主动对当前最优排列做邻域搜索，直接跳出排列空间局部最优

    编码：连续值向量 pos ∈ [0,1]^n，argsort(pos) 得到访问排列。
    与 StdPSO 使用完全相同的编码和适应度函数，保证对比公平性。
    """
    def __init__(self, tasks, depot, terrain,
                 n_par=40, k_max=90,
                 w_max=0.9, w_min=0.35,
                 c1=1.5, c2=1.5,
                 two_opt_interval=20,
                 seed=0):
        self.tasks            = tasks
        self.depot            = depot
        self.terrain          = terrain
        self.n                = len(tasks)
        self.n_par            = n_par
        self.k_max            = k_max
        self.w_max            = w_max
        self.w_min            = w_min
        self.c1               = c1
        self.c2               = c2
        self.two_opt_interval = two_opt_interval
        self.history          = []
        self.rng              = np.random.RandomState(seed)

    def _fitness(self, pos):
        return order_to_cost(np.argsort(pos).tolist(),
                             self.tasks, self.depot, self.terrain)

    def _two_opt_order(self, order, max_iter=15):
        """对排列做 2-opt 局部搜索"""
        best = list(order)
        best_f = order_to_cost(best, self.tasks, self.depot, self.terrain)
        improved = True; it = 0
        while improved and it < max_iter:
            improved = False; it += 1
            for i in range(self.n - 1):
                for j in range(i + 2, self.n):
                    cand = best[:i] + best[i:j+1][::-1] + best[j+1:]
                    cand_f = order_to_cost(cand, self.tasks, self.depot, self.terrain)
                    if cand_f < best_f - 1e-8:
                        best, best_f = cand, cand_f; improved = True
        return best, best_f

    def run(self):
        if self.n == 0:
            return [], 0., [], 0., []
        t0 = time.time()

        # ── 改进项1：Logistic 混沌初始化 ──────────────────────
        pos = np.zeros((self.n_par, self.n))
        for i in range(self.n_par):
            x = 0.1 + 0.8 * (i / self.n_par)
            for j in range(self.n):
                x = 3.9 * x * (1 - x)
                pos[i, j] = np.clip(x, 1e-6, 1 - 1e-6)

        vel = self.rng.uniform(-0.1, 0.1, pos.shape)
        pbp = pos.copy()
        pbf = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
        gi  = pbf.argmin()
        gbp = pbp[gi].copy()
        gbf = pbf[gi]

        for k in range(self.k_max):
            # ── 改进项2：线性递减惯性权重 ─────────────────────
            w = self.w_max - (self.w_max - self.w_min) * k / self.k_max

            r1  = self.rng.rand(self.n_par, self.n)
            r2  = self.rng.rand(self.n_par, self.n)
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

            # ── 改进项3：周期性 2-opt ──────────────────────────
            if (k + 1) % self.two_opt_interval == 0:
                cur_order = np.argsort(gbp).tolist()
                refined, refined_f = self._two_opt_order(cur_order)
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
        path  = build_path(order, self.tasks, self.depot, self.terrain)
        return order, gbf, self.history, time.time() - t0, path

# ──────────────────────────────────────────────
#  算法 2：StdPSO（标准PSO，对比基线）
# ──────────────────────────────────────────────
class StdPSO:
    """
    标准 PSO（对比基线）

    与 IPSO 使用完全相同的连续值编码和适应度函数。
    区别仅在于：
      - 固定惯性权重 w=0.729（Clerc & Kennedy 收敛系数）
      - 纯随机均匀初始化（无混沌）
      - 无 Lévy 飞行扰动
      - 无 2-opt 局部搜索
    """
    def __init__(self, tasks, depot, terrain,
                 n_par=40, k_max=90,
                 w=0.729, c1=1.5, c2=1.5, seed=0):
        self.tasks   = tasks
        self.depot   = depot
        self.terrain = terrain
        self.n       = len(tasks)
        self.n_par   = n_par
        self.k_max   = k_max
        self.w       = w
        self.c1      = c1
        self.c2      = c2
        self.history = []
        self.rng     = np.random.RandomState(seed)

    def _fitness(self, pos):
        return order_to_cost(np.argsort(pos).tolist(),
                             self.tasks, self.depot, self.terrain)

    def run(self):
        if self.n == 0:
            return [], 0., [], 0., []
        t0  = time.time()
        pos = self.rng.uniform(0, 1, (self.n_par, self.n))
        vel = self.rng.uniform(-0.1, 0.1, pos.shape)
        pbp = pos.copy()
        pbf = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
        gi  = pbf.argmin()
        gbp = pbp[gi].copy()
        gbf = pbf[gi]

        for _ in range(self.k_max):
            r1  = self.rng.rand(self.n_par, self.n)
            r2  = self.rng.rand(self.n_par, self.n)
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
        path  = build_path(order, self.tasks, self.depot, self.terrain)
        return order, gbf, self.history, time.time() - t0, path

# ──────────────────────────────────────────────
#  算法 3：GA（遗传算法）
# ──────────────────────────────────────────────
class GA:
    """遗传算法：OX交叉 + 交换变异 + 锦标赛选择"""
    def __init__(self, tasks, depot, terrain,
                 pop_size=30, generations=80,
                 cx_prob=0.85, mut_prob=0.15, seed=0):
        self.tasks      = tasks
        self.depot      = depot
        self.terrain    = terrain
        self.n          = len(tasks)
        self.pop_size   = pop_size
        self.generations= generations
        self.cx_prob    = cx_prob
        self.mut_prob   = mut_prob
        self.history    = []
        self.rng        = np.random.RandomState(seed)

    def _cost(self, order):
        return order_to_cost(order, self.tasks, self.depot, self.terrain)

    def _ox_cross(self, p1, p2):
        """Order crossover (OX)"""
        n = len(p1)
        if n < 3:
            return p1[:], p2[:]
        i, j = sorted(self.rng.choice(n, 2, replace=False))
        def ox(a, b):
            mid  = a[i:j+1]
            rest = [x for x in b if x not in mid]
            return rest[:i] + mid + rest[i:]
        return ox(p1, p2), ox(p2, p1)

    def run(self):
        if self.n == 0:
            return [], 0., [], 0., []
        t0  = time.time()
        pop = [list(self.rng.permutation(self.n))
               for _ in range(self.pop_size)]
        best_order = min(pop, key=self._cost)
        best_f     = self._cost(best_order)

        for _ in range(self.generations):
            scored = sorted(pop, key=self._cost)
            if self._cost(scored[0]) < best_f:
                best_f     = self._cost(scored[0])
                best_order = scored[0][:]
            self.history.append(best_f)

            new_pop = [scored[0][:], scored[1][:]]
            while len(new_pop) < self.pop_size:
                # 锦标赛选择
                def pick():
                    cands = [scored[self.rng.randint(len(scored))]
                             for _ in range(3)]
                    return min(cands, key=self._cost)
                p1, p2 = pick(), pick()
                c1, c2 = (self._ox_cross(p1, p2)
                          if self.rng.rand() < self.cx_prob and self.n >= 3
                          else (p1[:], p2[:]))
                for ch in (c1, c2):
                    if self.rng.rand() < self.mut_prob and self.n >= 2:
                        a, b = self.rng.choice(self.n, 2, replace=False)
                        ch[a], ch[b] = ch[b], ch[a]
                    new_pop.append(ch)
                    if len(new_pop) >= self.pop_size:
                        break
            pop = new_pop[:self.pop_size]

        path = build_path(best_order, self.tasks, self.depot, self.terrain)
        return best_order, best_f, self.history, time.time() - t0, path

# ──────────────────────────────────────────────
#  算法 4：APF（人工势场，贪心）
# ──────────────────────────────────────────────
class APF:
    """人工势场：吸引力指向目标 + 斥力避开高坡"""
    def __init__(self, tasks, depot, terrain,
                 k_att=1.0, k_rep=0.03, seed=0):
        self.tasks   = tasks
        self.depot   = depot
        self.terrain = terrain
        self.n       = len(tasks)
        self.k_att   = k_att
        self.k_rep   = k_rep
        self.history = []

    def _slope(self, x, y, eps=30.):
        sx = abs(get_height(x+eps, y, self.terrain)
               - get_height(x-eps, y, self.terrain)) / (2*eps)
        sy = abs(get_height(x, y+eps, self.terrain)
               - get_height(x, y-eps, self.terrain)) / (2*eps)
        return math.sqrt(sx**2 + sy**2)

    def run(self):
        if self.n == 0:
            return [], 0., [], 0., []
        t0 = time.time()
        unvisited = set(range(self.n))
        order = []
        cx, cy = self.depot[0], self.depot[1]

        while unvisited:
            # 计算各候选点的势场得分
            scores = []
            for i in unvisited:
                tx, ty = self.tasks[i][0], self.tasks[i][1]
                dist   = math.hypot(tx - cx, ty - cy) + 1e-9
                att    = self.k_att / dist               # 吸引力
                sl     = self._slope((cx+tx)/2, (cy+ty)/2)
                rep    = self.k_rep * sl                  # 排斥力
                score  = att - rep
                scores.append((score, i))
            best_i = max(scores, key=lambda x: x[0])[1]
            order.append(best_i)
            unvisited.remove(best_i)
            cx, cy = self.tasks[best_i][0], self.tasks[best_i][1]

        cost = order_to_cost(order, self.tasks, self.depot, self.terrain)
        self.history = [cost]
        path = build_path(order, self.tasks, self.depot, self.terrain)
        return order, cost, self.history, time.time() - t0, path

# ──────────────────────────────────────────────
#  消融实验配置
# ──────────────────────────────────────────────
ABLATION_CONFIGS = [
    {'name': 'IPSO (Full)',     'chaos': True,  'adaptive_w': True,  'two_opt': True},
    {'name': 'w/o Chaos Init',  'chaos': False, 'adaptive_w': True,  'two_opt': True},
    {'name': 'w/o Adaptive w',  'chaos': True,  'adaptive_w': False, 'two_opt': True},
    {'name': 'w/o 2-opt',       'chaos': True,  'adaptive_w': True,  'two_opt': False},
    {'name': 'StdPSO (None)',   'chaos': False, 'adaptive_w': False, 'two_opt': False},
]

class IPSO_Ablation:
    """
    消融实验用PSO，通过开关控制各改进组件：
      chaos      : Logistic 混沌初始化（解决早熟收敛）
      adaptive_w : 线性递减惯性权重（解决平台期停滞）
      two_opt    : 周期性 2-opt 局部搜索（强化跳出能力）
    """
    def __init__(self, tasks, depot, terrain,
                 n_par=40, k_max=90, seed=0,
                 chaos=True, adaptive_w=True, two_opt=True):
        self.tasks      = tasks
        self.depot      = depot
        self.terrain    = terrain
        self.n          = len(tasks)
        self.n_par      = n_par
        self.k_max      = k_max
        self.chaos      = chaos
        self.adaptive_w = adaptive_w
        self.two_opt    = two_opt
        self.history    = []
        self.rng        = np.random.RandomState(seed)

    def _fitness(self, pos):
        return order_to_cost(np.argsort(pos).tolist(),
                             self.tasks, self.depot, self.terrain)

    def _two_opt_local(self, order, max_iter=15):
        best = list(order)
        best_f = order_to_cost(best, self.tasks, self.depot, self.terrain)
        improved = True; it = 0
        while improved and it < max_iter:
            improved = False; it += 1
            for i in range(self.n - 1):
                for j in range(i + 2, self.n):
                    new_o = best[:i] + best[i:j+1][::-1] + best[j+1:]
                    new_f = order_to_cost(new_o, self.tasks, self.depot, self.terrain)
                    if new_f < best_f - 1e-8:
                        best = new_o; best_f = new_f; improved = True
        return best, best_f

    def run(self):
        if self.n == 0:
            return 0., []

        pos = np.zeros((self.n_par, self.n))
        if self.chaos:
            for i in range(self.n_par):
                x = 0.1 + 0.8 * (i / self.n_par)
                for j in range(self.n):
                    x = 3.9 * x * (1 - x)
                    pos[i, j] = np.clip(x, 1e-6, 1 - 1e-6)
        else:
            pos = self.rng.uniform(0, 1, (self.n_par, self.n))

        vel = self.rng.uniform(-0.1, 0.1, pos.shape)
        pbp = pos.copy()
        pbf = np.array([self._fitness(pos[i]) for i in range(self.n_par)])
        gi  = int(np.argmin(pbf))
        gbp = pbp[gi].copy()
        gbf = pbf[gi]

        c1, c2 = 2.05, 2.05
        TWO_OPT_INTERVAL = 20

        for k in range(self.k_max):
            w = (0.9 - (0.9 - 0.35) * k / self.k_max) if self.adaptive_w else 0.729

            r1 = self.rng.rand(self.n_par, self.n)
            r2 = self.rng.rand(self.n_par, self.n)
            vel = np.clip(w * vel
                          + c1 * r1 * (pbp - pos)
                          + c2 * r2 * (gbp - pos),
                          -0.5, 0.5)
            pos = np.clip(pos + vel, 0, 1)
            fit = np.array([self._fitness(pos[i]) for i in range(self.n_par)])

            imp = fit < pbf
            pbp[imp] = pos[imp].copy(); pbf[imp] = fit[imp]
            gi2 = int(np.argmin(pbf))
            if pbf[gi2] < gbf:
                gbp = pbp[gi2].copy(); gbf = pbf[gi2]

            if self.two_opt and (k + 1) % TWO_OPT_INTERVAL == 0:
                cur_order = np.argsort(gbp).tolist()
                refined, refined_f = self._two_opt_local(cur_order)
                if refined_f < gbf:
                    gbf = refined_f
                    gbp = np.zeros(self.n)
                    for rank, idx in enumerate(refined):
                        gbp[idx] = (rank + 1) / (self.n + 1)
                    best_p = pbf.argmin()
                    pbp[best_p] = gbp.copy(); pbf[best_p] = gbf

            self.history.append(gbf)

        return gbf, self.history

# ──────────────────────────────────────────────
#  可视化
# ──────────────────────────────────────────────
def plot_3d_paths(algo_results, terrain, pts, depot, scene_info, save_path):
    """
    图1：3D路径对比（参考文献图(a)(b)）
    左列=IPSO，右列=StdPSO（可扩展到4个子图）
    """
    algo_names = list(algo_results.keys())
    n_algo = len(algo_names)
    cols   = 2
    rows   = math.ceil(n_algo / cols)

    fig = plt.figure(figsize=(6 * cols, 5 * rows))
    fig.patch.set_facecolor('white')

    g  = terrain.shape[0]
    xd = np.linspace(0, WORLD, g // 2)
    yd = np.linspace(0, WORLD, g // 2)
    Xd, Yd = np.meshgrid(xd, yd)
    Zd = terrain[::2, ::2].T

    for idx, name in enumerate(algo_names):
        ax = fig.add_subplot(rows, cols, idx + 1, projection='3d')
        ax.set_facecolor('white')

        ax.plot_surface(Xd, Yd, Zd, cmap='terrain',
                        alpha=0.42, linewidth=0, antialiased=False)

        path = algo_results[name]['path']
        if path:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            pz = [p[2] for p in path]
            st = ALGO_STYLES.get(name, {'color': '#444444', 'lw': 1.5})
            ax.plot(px, py, pz, color=st['color'],
                    lw=1.25, zorder=5, label=name)
            if len(px) > 8:
                step = max(4, len(px) // 5)
                for j in range(step, len(px), step):
                    dx, dy, dz = px[j] - px[j-1], py[j] - py[j-1], pz[j] - pz[j-1]
                    ax.quiver(px[j-1], py[j-1], pz[j-1], dx, dy, dz,
                              length=80.0, normalize=True, color=st['color'],
                              arrow_length_ratio=0.35, linewidth=0.8, alpha=0.95)

        # 任务点
        tx = [p[0] for p in pts]
        ty = [p[1] for p in pts]
        tz = [p[2] for p in pts]
        ax.scatter(tx, ty, tz, c='white', s=18, zorder=6,
                   edgecolors='#333333', linewidths=0.45, depthshade=False)

        # 起降点
        ax.scatter([depot[0]], [depot[1]], [depot[2]],
                   c='white', s=80, marker='*', zorder=7,
                   edgecolors='black', linewidths=1.0)

        J = algo_results[name]['J']
        ax.set_title(f'{name}  (J={J:.4f})', fontsize=9, pad=4)
        ax.set_xlabel('X (m)', labelpad=3, fontsize=8)
        ax.set_ylabel('Y (m)', labelpad=3, fontsize=8)
        ax.set_zlabel('Z (m)', labelpad=3, fontsize=8)
        ax.view_init(elev=28, azim=-55)
        ax.tick_params(labelsize=7)

    fig.suptitle(f'3D Path Comparison — {scene_info["name"]}'
                 f'  (N={N_WP}, H_max={scene_info["h_max"]}m)',
                 y=1.01, fontsize=10)
    plt.tight_layout(pad=2.0)
    save_figure(fig, save_path)


def plot_2d_paths(algo_results, terrain, pts, depot, scene_info, save_path):
    """
    图2：2D俯视路径对比（参考文献图(c)(d)）
    """
    algo_names = list(algo_results.keys())
    n_algo = len(algo_names)
    cols   = 2
    rows   = math.ceil(n_algo / cols)

    g  = terrain.shape[0]
    xs = np.linspace(0, WORLD, g)
    ys = np.linspace(0, WORLD, g)
    X, Y = np.meshgrid(xs, ys)

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    fig.patch.set_facecolor('white')
    axes = np.array(axes).flatten()

    for idx, name in enumerate(algo_names):
        ax  = axes[idx]
        ax.set_facecolor('white')

        # 地形等高线
        ax.contourf(X, Y, terrain.T, levels=15,
                    cmap='Greys', alpha=0.40)
        ax.contour(X, Y, terrain.T, levels=6,
                   colors='#888888', alpha=0.35, linewidths=0.4)

        path = algo_results[name]['path']
        st   = ALGO_STYLES.get(name, {'color': '#444444', 'lw': 1.5})
        if path:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            ax.plot(px, py, color=st['color'], lw=st['lw'], zorder=4)
            # 起点箭头
            if len(px) > 5:
                ax.annotate('', xy=(px[4], py[4]), xytext=(px[0], py[0]),
                            arrowprops=dict(arrowstyle='->', color=st['color'],
                                            lw=1.2))

        # 任务点
        ax.scatter([p[0] for p in pts], [p[1] for p in pts],
                   c='#555555', s=25, zorder=5,
                   edgecolors='white', linewidths=0.4, label='Waypoints')
        # 起降点
        ax.scatter(depot[0], depot[1], c='white', s=120,
                   marker='*', zorder=6, edgecolors='black',
                   linewidths=1.2, label='Depot')

        J = algo_results[name]['J']
        ax.set_title(f'{name}  (J={J:.4f})', fontsize=9, pad=4)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_xlim(0, WORLD); ax.set_ylim(0, WORLD)
        ax.legend(loc='upper right', fontsize=7, framealpha=0.8,
                  edgecolor='#cccccc')
        for sp in ax.spines.values():
            sp.set_edgecolor('#cccccc')

    # 隐藏多余子图
    for i in range(n_algo, len(axes)):
        axes[i].set_visible(False)

    fig.suptitle(f'2D Top-View Path — {scene_info["name"]}',
                 y=1.01, fontsize=10)
    plt.tight_layout(pad=2.0)
    save_figure(fig, save_path)


def plot_convergence(algo_results, scene_info, save_path):
    """
    图3：收敛曲线（参考文献图(e)(f)）
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    all_hist_vals = []
    for name, res in algo_results.items():
        hist = res['hist']
        if not hist:
            continue
        all_hist_vals.extend([v for v in hist if v > 0])
        st = ALGO_STYLES.get(name, {'color': '#666666', 'ls': '-', 'lw': 1.5})
        ax.plot(range(1, len(hist) + 1), hist,
                color=st['color'], lw=st['lw'], ls=st['ls'],
                label=f"{name} (final={hist[-1]:.4f})")

    ax.set_xlabel('Iteration')
    if all_hist_vals and max(all_hist_vals) / max(min(all_hist_vals), 1e-9) > 8:
        ax.set_yscale('log')
        ax.set_ylabel('Objective Function J (log scale)')
    else:
        ax.set_ylabel('Objective Function J')
    ax.set_title(f'Convergence Curves — {scene_info["name"]}')
    ax.legend(framealpha=0.85, edgecolor='#cccccc')
    ax.grid(True, alpha=0.25, linestyle='--', color='#aaaaaa')
    for sp in ax.spines.values():
        sp.set_edgecolor('#cccccc')

    plt.tight_layout()
    save_figure(fig, save_path)


def plot_metric_table(algo_results, scene_info, save_path):
    """
    图4：指标对比柱状图（J / 路径长度 / 高度稳定性 / 转向代价）
    """
    algo_names = list(algo_results.keys())
    metrics = [
        ('J',        'Objective J\n(lower is better)'),
        ('length',   'Path Length (m)\n(lower is better)'),
        ('h_std',    'Height Std (m)\n(lower is better)'),
        ('turn',     'Turn Cost\n(lower is better)'),
    ]

    x      = np.arange(len(algo_names))
    colors = ['#333333', '#777777']

    fig, axes = plt.subplots(1, 4, figsize=(9, 4.5))
    fig.patch.set_facecolor('white')

    for ax, (key, title) in zip(axes, metrics):
        ax.set_facecolor('white')
        vals = [algo_results[n][key] for n in algo_names]
        best = np.argmin(vals)
        bars = ax.bar(x, vals, width=0.55, color=colors, alpha=0.85)

        # IPSO 黑框
        bars[0].set_edgecolor('black')
        bars[0].set_linewidth(2.0)

        # 最优金框
        if best != 0:
            bars[best].set_edgecolor('#C9A96E')
            bars[best].set_linewidth(2.0)

        for xi, v in enumerate(vals):
            ax.text(xi, v * 1.02,
                    f'{v:.3f}' if v < 1 else f'{v:.1f}',
                    ha='center', va='bottom', fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels(algo_names, rotation=10, ha='right', fontsize=8)
        ax.set_title(title, fontsize=8.5, pad=4)
        ax.grid(axis='y', alpha=0.2, linestyle='--', color='#aaaaaa')
        for sp in ax.spines.values():
            sp.set_edgecolor('#cccccc')

    fig.suptitle(f'Performance Comparison — {scene_info["name"]}  (N={N_WP})',
                 y=1.02, fontsize=10)
    plt.tight_layout(pad=1.5)
    save_figure(fig, save_path)


def plot_metric_profile(algo_results, scene_info, save_path):
    """Line-based normalised performance profile, used as a thesis-friendly alternative to bars."""
    algo_names = list(algo_results.keys())
    metrics = [
        ('J', 'Objective J'),
        ('length', 'Length'),
        ('h_std', 'Height Std'),
        ('turn', 'Turn Cost'),
    ]
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    for name in algo_names:
        vals = []
        for key, _ in metrics:
            raw = np.array([algo_results[n][key] for n in algo_names], dtype=float)
            best = max(np.min(raw), 1e-9)
            vals.append(algo_results[name][key] / best)
        st = ALGO_STYLES.get(name, {'color': '#666666', 'ls': '-', 'lw': 1.5, 'marker': 'o'})
        ax.plot(x, vals, color=st.get('color', '#666666'),
                ls=st.get('ls', '-'), lw=st.get('lw', 1.8),
                marker=st.get('marker', 'o'), ms=5,
                markerfacecolor='white', label=name)

    ax.axhline(1.0, color='#999999', lw=0.8, ls=':', zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel('Normalised value (best = 1.0, lower is better)')
    ax.set_title(f'Normalised Algorithm Performance Profile - {scene_info["name"]}')
    ax.legend(framealpha=0.88, edgecolor='#cccccc', fontsize=8)
    ax.grid(True, axis='y', alpha=0.25, linestyle='--', color='#aaaaaa')
    for sp in ax.spines.values():
        sp.set_edgecolor('#cccccc')
    plt.tight_layout()
    save_figure(fig, save_path)


def export_ch4_algorithm_table(algo_results, scene_info, save_path):
    """Export a thesis-style final-performance table for Chapter 4."""
    algo_names = list(algo_results.keys())
    best_J = min(algo_results[n]['J'] for n in algo_names)
    rows = []
    csv_rows = []
    for rank, name in enumerate(sorted(algo_names, key=lambda n: algo_results[n]['J']), start=1):
        r = algo_results[name]
        gap = (r['J'] - best_J) / max(best_J, 1e-12) * 100.0
        rows.append([
            name,
            f"{r['J']:.4f}",
            f"{r['length']:.1f}",
            f"{r['h_std']:.2f}",
            f"{r['turn']:.4f}",
            f"{r['rt']:.2f}",
            str(rank),
            f"{gap:.1f}%",
        ])
        csv_rows.append([name, r['J'], r['length'], r['h_std'], r['turn'], r['rt'], rank, gap])

    csv_path = os.path.splitext(save_path)[0] + '.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['algorithm', 'objective_J', 'path_length_m',
                    'height_std_m', 'turn_cost', 'runtime_s',
                    'rank', 'gap_to_best_percent'])
        w.writerows(csv_rows)
    print(f"  -> {csv_path}")

    columns = ['Algorithm', 'J ↓', 'Length (m) ↓', 'H std (m) ↓',
               'Turn ↓', 'Time (s)', 'Rank', 'Gap']
    fig, ax = plt.subplots(figsize=(10.8, 2.0 + 0.36 * len(rows)))
    fig.patch.set_facecolor('white')
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=columns, cellLoc='center',
                     colLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1.0, 1.28)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#7f8790')
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_facecolor('#E9EEF3')
            cell.set_text_props(weight='bold', color='#1f2933')
        elif r == 1:
            cell.set_facecolor('#EEF6F1')
            cell.set_text_props(weight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#F8FAFC')
        else:
            cell.set_facecolor('white')
    ax.set_title(f'Final Path-Planning Performance - {scene_info["name"]}',
                 fontsize=10.5, fontweight='bold', pad=12)
    plt.tight_layout()
    save_figure(fig, save_path)


def export_ch4_ablation_table(abl_results, scene_info, save_path):
    """Export a thesis-style ablation table for Chapter 4."""
    full = abl_results[0]['J']
    rows = []
    csv_rows = []
    for r in abl_results:
        deg = (r['J'] - full) / max(full, 1e-12) * 100.0
        rows.append([
            r['name'],
            f"{r['J']:.4f}",
            f"{r.get('J_std', 0.0):.4f}",
            '-' if r is abl_results[0] else f"{deg:.1f}%",
        ])
        csv_rows.append([r['name'], r['J'], r.get('J_std', 0.0), deg])

    csv_path = os.path.splitext(save_path)[0] + '.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['variant', 'objective_J_mean', 'objective_J_std',
                    'degradation_vs_full_percent'])
        w.writerows(csv_rows)
    print(f"  -> {csv_path}")

    columns = ['Variant', 'J mean ↓', 'J std', 'Degradation']
    fig, ax = plt.subplots(figsize=(8.6, 2.0 + 0.34 * len(rows)))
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
        elif r == 1:
            cell.set_facecolor('#EEF6F1')
            cell.set_text_props(weight='bold')
        elif r % 2 == 0:
            cell.set_facecolor('#F8FAFC')
        else:
            cell.set_facecolor('white')
    ax.set_title(f'Ablation Results - {scene_info["name"]}',
                 fontsize=10.5, fontweight='bold', pad=12)
    plt.tight_layout()
    save_figure(fig, save_path)


def plot_ablation(abl_results, scene_info, save_path):
    """
    图5：消融实验（柱状 + 收敛曲线）
    """
    names  = [r['name'] for r in abl_results]
    j_vals = [r['J']    for r in abl_results]
    hists  = [r['hist'] for r in abl_results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor('white')

    # ── 左：柱状 ──────────────────
    ax1.set_facecolor('white')
    x   = np.arange(len(names))
    clrs = ['#222222'] + ['#666666'] * (len(names) - 2) + ['#BBBBBB']
    j_stds = [r.get('J_std', 0.) for r in abl_results]
    bars = ax1.bar(x, j_vals, width=0.55, color=clrs, alpha=0.88)
    ax1.errorbar(x, j_vals, yerr=j_stds, fmt='none',
                 color='black', capsize=3, lw=1, zorder=5)
    bars[0].set_edgecolor('black')
    bars[0].set_linewidth(2.0)

    # 相对退化百分比
    base = j_vals[0]
    for xi, v in enumerate(j_vals):
        pct = (v - base) / (base + 1e-9) * 100
        label = f'{v:.4f}\n(+{pct:.1f}%)' if xi > 0 else f'{v:.4f}'
        ax1.text(xi, v * 1.02, label, ha='center', va='bottom', fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha='right', fontsize=8)
    ax1.set_ylabel('Objective Function J')
    ax1.set_title('Ablation Study — Component Contribution')
    ax1.grid(axis='y', alpha=0.2, linestyle='--', color='#aaaaaa')
    for sp in ax1.spines.values():
        sp.set_edgecolor('#cccccc')

    # ── 右：收敛曲线 ──────────────
    ax2.set_facecolor('white')
    line_styles = ['-', '--', '-.', ':', (0, (5, 2)), (0, (1, 1))]
    line_colors = ['#1B4D3E', '#7A4D00', '#4B4E6D', '#8C2F39', '#5B5B5B', '#B00020']
    markers = ['o', 's', '^', 'D', 'v', 'X']
    all_hist_vals = []
    for i, (name, hist) in enumerate(zip(names, hists)):
        if hist:
            all_hist_vals.extend([v for v in hist if v > 0])
            ax2.plot(range(1, len(hist) + 1), hist,
                     color=line_colors[i % len(line_colors)],
                     ls=line_styles[i % len(line_styles)],
                     marker=markers[i % len(markers)],
                     markevery=max(1, len(hist)//6), ms=4,
                     lw=1.8, label=name)
    ax2.set_xlabel('Iteration')
    if all_hist_vals and max(all_hist_vals) / max(min(all_hist_vals), 1e-9) > 8:
        ax2.set_yscale('log')
        ax2.set_ylabel('Objective Function J (log scale)')
    else:
        ax2.set_ylabel('Objective Function J')
    ax2.set_title('Ablation Study — Convergence')
    ax2.legend(framealpha=0.85, fontsize=7.5, edgecolor='#cccccc')
    ax2.grid(True, alpha=0.2, linestyle='--', color='#aaaaaa')
    for sp in ax2.spines.values():
        sp.set_edgecolor('#cccccc')

    fig.suptitle(f'Ablation Experiment — {scene_info["name"]}',
                 y=1.02, fontsize=10)
    plt.tight_layout(pad=1.5)
    save_figure(fig, save_path)


# ──────────────────────────────────────────────
#  主流程
# ──────────────────────────────────────────────
class FairGA(GA):
    """GA variant that evaluates every chromosome once per generation."""
    def run(self):
        if self.n == 0:
            return [], 0., [], 0., []
        t0 = time.time()
        pop = [list(self.rng.permutation(self.n))
               for _ in range(self.pop_size)]
        fitness = np.asarray([self._cost(ind) for ind in pop], dtype=float)
        best_idx = int(np.argmin(fitness))
        best_order = pop[best_idx][:]
        best_f = float(fitness[best_idx])

        for _ in range(self.generations):
            ranked_idx = np.argsort(fitness)
            new_pop = [pop[int(ranked_idx[0])][:], pop[int(ranked_idx[1])][:]]

            def pick():
                candidates = self.rng.randint(self.pop_size, size=3)
                winner = int(candidates[np.argmin(fitness[candidates])])
                return pop[winner][:]

            while len(new_pop) < self.pop_size:
                p1, p2 = pick(), pick()
                c1, c2 = (self._ox_cross(p1, p2)
                          if self.rng.rand() < self.cx_prob and self.n >= 3
                          else (p1[:], p2[:]))
                for child in (c1, c2):
                    if self.rng.rand() < self.mut_prob and self.n >= 2:
                        a, b = self.rng.choice(self.n, 2, replace=False)
                        child[a], child[b] = child[b], child[a]
                    new_pop.append(child)
                    if len(new_pop) >= self.pop_size:
                        break

            pop = new_pop[:self.pop_size]
            fitness = np.asarray([self._cost(ind) for ind in pop], dtype=float)
            generation_best = int(np.argmin(fitness))
            if fitness[generation_best] < best_f:
                best_f = float(fitness[generation_best])
                best_order = pop[generation_best][:]
            self.history.append(best_f)

        path = build_path(best_order, self.tasks, self.depot, self.terrain)
        return best_order, best_f, self.history, time.time() - t0, path


FAIR_ALGORITHMS = ('IPSO', 'GA', 'StdPSO')


def run_fair_algorithm(name, pts, depot, terrain, population, iterations, seed):
    """Run one algorithm under the shared instance and budget settings."""
    global FITNESS_EVAL_COUNT
    FITNESS_EVAL_COUNT = 0

    if name == 'IPSO':
        algo = IPSO(pts, depot, terrain, n_par=population,
                    k_max=iterations, seed=seed)
    elif name == 'StdPSO':
        algo = StdPSO(pts, depot, terrain, n_par=population,
                      k_max=iterations, seed=seed)
    elif name == 'GA':
        algo = FairGA(pts, depot, terrain, pop_size=population,
                      generations=iterations, cx_prob=0.85,
                      mut_prob=0.15, seed=seed)
    else:
        raise ValueError(f'Unknown algorithm: {name}')

    order, J, hist, runtime, path = algo.run()
    length = float(path_length(path))
    return {
        'J': float(J),
        'hist': [float(v) for v in hist],
        'rt': float(runtime),
        'path': path,
        'order': order,
        'length': length,
        'h_std': float(path_height_std(path)),
        'turn': float(path_turn_cost(path)),
        'mission_time_s': float(length / V_CRUISE),
        'fitness_evals': int(FITNESS_EVAL_COUNT),
        'seed': int(seed),
    }


def aggregate_fair_trials(trial_records):
    """Summarise repeated trials and retain the run closest to the mean J."""
    aggregated = {}
    for name, records in trial_records.items():
        j_values = np.asarray([r['J'] for r in records], dtype=float)
        representative = records[int(np.argmin(np.abs(j_values - j_values.mean())))]
        row = dict(representative)
        row['all_J'] = j_values.tolist()
        row['all_hist'] = [r['hist'] for r in records]
        for metric in ('J', 'length', 'h_std', 'turn', 'mission_time_s',
                       'rt', 'fitness_evals'):
            values = np.asarray([r[metric] for r in records], dtype=float)
            row[f'{metric}_mean'] = float(values.mean())
            row[f'{metric}_std'] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        row['J'] = row['J_mean']
        aggregated[name] = row
    return aggregated


def paired_wilcoxon(x, y):
    """Return a two-sided paired Wilcoxon p-value when it is identifiable."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.allclose(x, y):
        return 1.0
    try:
        return float(wilcoxon(x, y, alternative='two-sided').pvalue)
    except ValueError:
        return float('nan')


def export_fair_csv(aggregated, scene_info, save_path):
    fields = [
        'scene', 'algorithm', 'trials',
        'J_mean', 'J_std', 'length_mean', 'length_std',
        'h_std_mean', 'h_std_std', 'turn_mean', 'turn_std',
        'mission_time_mean_s', 'mission_time_std_s',
        'runtime_mean_s', 'runtime_std_s',
        'fitness_evals_mean', 'fitness_evals_std',
        'p_vs_IPSO_J',
    ]
    with open(save_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name in FAIR_ALGORITHMS:
            r = aggregated[name]
            writer.writerow({
                'scene': f"S{scene_info['level']}",
                'algorithm': name,
                'trials': len(r['all_J']),
                'J_mean': r['J_mean'],
                'J_std': r['J_std'],
                'length_mean': r['length_mean'],
                'length_std': r['length_std'],
                'h_std_mean': r['h_std_mean'],
                'h_std_std': r['h_std_std'],
                'turn_mean': r['turn_mean'],
                'turn_std': r['turn_std'],
                'mission_time_mean_s': r['mission_time_s_mean'],
                'mission_time_std_s': r['mission_time_s_std'],
                'runtime_mean_s': r['rt_mean'],
                'runtime_std_s': r['rt_std'],
                'fitness_evals_mean': r['fitness_evals_mean'],
                'fitness_evals_std': r['fitness_evals_std'],
                'p_vs_IPSO_J': 1.0 if name == 'IPSO' else paired_wilcoxon(
                    aggregated['IPSO']['all_J'], r['all_J']),
            })


def plot_fair_convergence(aggregated, scene_info, save_path):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.patch.set_facecolor('white')
    for name in FAIR_ALGORITHMS:
        histories = aggregated[name]['all_hist']
        min_len = min(len(h) for h in histories)
        values = np.asarray([h[:min_len] for h in histories], dtype=float)
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(min_len)
        x = np.arange(1, min_len + 1)
        style = ALGO_STYLES[name]
        ax.plot(x, mean, color=style['color'], ls=style['ls'],
                lw=style['lw'], label=name)
        ax.fill_between(x, mean - std, mean + std,
                        color=style['color'], alpha=0.12, linewidth=0)
    ax.set_xlabel('Iteration / generation')
    ax.set_ylabel('Best objective value J')
    ax.set_title(f'Mean convergence with standard deviation - {scene_info["name"]}')
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.legend(frameon=True)
    plt.tight_layout()
    save_figure(fig, save_path)


def export_fair_table(aggregated, scene_info, save_path):
    """Create a thesis-ready mean +/- standard deviation table."""
    columns = ['Algorithm', 'J', 'Path length (m)', 'Height SD (m)',
               'Turn cost', 'T_est (s)', 'Runtime (s)']
    rows = []
    for name in FAIR_ALGORITHMS:
        r = aggregated[name]
        rows.append([
            name,
            f"{r['J_mean']:.4f} +/- {r['J_std']:.4f}",
            f"{r['length_mean']:.1f} +/- {r['length_std']:.1f}",
            f"{r['h_std_mean']:.2f} +/- {r['h_std_std']:.2f}",
            f"{r['turn_mean']:.3f} +/- {r['turn_std']:.3f}",
            f"{r['mission_time_s_mean']:.1f} +/- {r['mission_time_s_std']:.1f}",
            f"{r['rt_mean']:.2f} +/- {r['rt_std']:.2f}",
        ])
    fig, ax = plt.subplots(figsize=(13, 2.8))
    ax.axis('off')
    table = ax.table(cellText=rows, colLabels=columns, loc='center',
                     cellLoc='center', colLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.65)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#555555')
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor('#E8E8E8')
            cell.set_text_props(weight='bold')
    ax.set_title(f'Fair GA comparison on {scene_info["name"]}', pad=12,
                 fontweight='bold')
    plt.tight_layout()
    save_figure(fig, save_path)


def export_fair_raw_trials(trial_records, scene_info, save_path):
    """Save per-run records for later table and figure revision."""
    fields = [
        'scene', 'algorithm', 'trial', 'seed', 'J', 'path_length_m',
        'height_std_m', 'turn_cost', 'mission_time_s', 'runtime_s',
        'fitness_evals', 'order'
    ]
    with open(save_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name in FAIR_ALGORITHMS:
            for trial, rec in enumerate(trial_records[name], start=1):
                writer.writerow({
                    'scene': f"S{scene_info['level']}",
                    'algorithm': name,
                    'trial': trial,
                    'seed': rec['seed'],
                    'J': rec['J'],
                    'path_length_m': rec['length'],
                    'height_std_m': rec['h_std'],
                    'turn_cost': rec['turn'],
                    'mission_time_s': rec['mission_time_s'],
                    'runtime_s': rec['rt'],
                    'fitness_evals': rec['fitness_evals'],
                    'order': ' '.join(map(str, rec['order'])),
                })


def fair_main():
    parser = argparse.ArgumentParser(
        description='Fair IPSO, GA and standard PSO comparison for Chapter 4.')
    parser.add_argument('--level', type=int, default=None,
                        help='Run only one terrain level (1, 2 or 3).')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--iterations', type=int, default=90,
                        help='Shared number of PSO iterations / GA generations.')
    parser.add_argument('--particles', type=int, default=40,
                        help='Shared PSO swarm size / GA population size.')
    parser.add_argument('--trials', type=int, default=15,
                        help='Number of paired repeated trials.')
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    scenes = SINGLE_UAV_SCENES
    if args.level:
        scenes = [s for s in scenes if s['level'] == args.level]

    combined_rows = []
    print('=' * 72)
    print('Chapter 4 fair comparison: IPSO vs GA vs StdPSO')
    print(f'Population={args.particles}, iterations/generations={args.iterations}, '
          f'paired trials={args.trials}')
    print('All methods share terrain, waypoints, depot and objective function.')
    print('=' * 72)

    for scene in scenes:
        terrain = make_gaussian_terrain(
            n_peaks=scene['n_peaks'], h_max=scene['h_max'],
            seed=scene['seed'], width_min=scene['width_min'],
            width_max=scene['width_max'], smooth_sigma=scene['smooth_sigma'],
            ridge_amp=scene['ridge_amp'])
        pts = make_single_uav_waypoints(terrain, seed=args.seed)
        depot = make_depot_center(terrain)
        trial_records = {name: [] for name in FAIR_ALGORITHMS}

        print(f"\n[S{scene['level']}] {scene['name']} - {len(pts)} waypoints")
        for trial in range(args.trials):
            paired_seed = args.seed + trial * 17
            for name in FAIR_ALGORITHMS:
                result = run_fair_algorithm(
                    name, pts, depot, terrain, args.particles,
                    args.iterations, paired_seed)
                trial_records[name].append(result)
            print(f"  trial {trial + 1:>2}/{args.trials}: " +
                  ', '.join(f"{n} J={trial_records[n][-1]['J']:.4f}"
                            for n in FAIR_ALGORITHMS))

        aggregated = aggregate_fair_trials(trial_records)
        prefix = os.path.join(OUT_DIR, f"ch4_GA_fair_S{scene['level']}")
        export_fair_raw_trials(trial_records, scene, f'{prefix}_raw_trials.csv')
        export_fair_csv(aggregated, scene, f'{prefix}_statistics.csv')
        export_fair_table(aggregated, scene, f'{prefix}_statistics_table.png')
        plot_fair_convergence(aggregated, scene, f'{prefix}_convergence.png')
        plot_3d_paths(aggregated, terrain, pts, depot, scene,
                      f'{prefix}_3d_paths.png')
        plot_2d_paths(aggregated, terrain, pts, depot, scene,
                      f'{prefix}_2d_paths.png')
        plot_metric_profile(aggregated, scene, f'{prefix}_metric_profile.png')

        for name in FAIR_ALGORITHMS:
            r = aggregated[name]
            p_value = 1.0 if name == 'IPSO' else paired_wilcoxon(
                aggregated['IPSO']['all_J'], r['all_J'])
            combined_rows.append({
                'scene': f"S{scene['level']}", 'algorithm': name,
                'trials': args.trials, 'population': args.particles,
                'iterations_or_generations': args.iterations,
                'J_mean': r['J_mean'], 'J_std': r['J_std'],
                'length_mean': r['length_mean'], 'length_std': r['length_std'],
                'height_sd_mean': r['h_std_mean'], 'height_sd_std': r['h_std_std'],
                'turn_mean': r['turn_mean'], 'turn_std': r['turn_std'],
                'mission_time_mean_s': r['mission_time_s_mean'],
                'mission_time_std_s': r['mission_time_s_std'],
                'runtime_mean_s': r['rt_mean'], 'runtime_std_s': r['rt_std'],
                'fitness_evals_mean': r['fitness_evals_mean'],
                'fitness_evals_std': r['fitness_evals_std'],
                'p_vs_IPSO_J': p_value,
            })
            print(f"  {name:<7} J={r['J_mean']:.4f} +/- {r['J_std']:.4f}; "
                  f"time={r['rt_mean']:.2f}s; evals={r['fitness_evals_mean']:.0f}; "
                  f"p(vs IPSO)={p_value:.4g}")

    combined_path = os.path.join(OUT_DIR, 'ch4_GA_fair_all_scenes.csv')
    if combined_rows:
        with open(combined_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
            writer.writeheader()
            writer.writerows(combined_rows)
    print(f'\nResults saved to: {OUT_DIR}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--level',  type=int, default=None,
                        help='只运行指定场景 (1/2)')
    parser.add_argument('--seed',   type=int, default=42)
    parser.add_argument('--pso-iter', type=int, default=90,
                        help='iterations for IPSO/StdPSO in the main comparison')
    parser.add_argument('--ablation-seeds', type=int, default=3,
                        help='number of random seeds used in the ablation study')
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Step 2: Single-UAV Path Planning (Chapter 4)")
    print(f"  N={N_WP}  Scenes: four mountainous terrain scenarios")
    print("  Algorithms: IPSO vs StdPSO")
    print("=" * 60)

    scenes = SINGLE_UAV_SCENES
    if args.level:
        scenes = [s for s in SINGLE_UAV_SCENES if s['level'] == args.level]

    for scene in scenes:
        print(f"\n  [S{scene['level']}] {scene['name']}  H_max={scene['h_max']}m")
        # 1. Simulated Gaussian terrain
        terrain = make_gaussian_terrain(
            n_peaks=scene['n_peaks'],
            h_max=scene['h_max'],
            seed=scene['seed'],
            width_min=scene['width_min'],
            width_max=scene['width_max'],
            smooth_sigma=scene['smooth_sigma'],
            ridge_amp=scene['ridge_amp']
        )

        # 2. 任务点
        pts   = make_single_uav_waypoints(terrain, seed=args.seed)
        depot = make_depot_center(terrain)
        print(f"    {len(pts)} waypoints  depot=({depot[0]:.0f},{depot[1]:.0f},{depot[2]:.0f})")

        # 3. 运行两种算法（IPSO vs StdPSO）
        algo_results = {}
        for name, AlgoCls, kw in [
            ('IPSO',   IPSO,   dict(n_par=40, k_max=args.pso_iter)),
            ('StdPSO', StdPSO, dict(n_par=40, k_max=args.pso_iter)),
        ]:
            kw['seed'] = args.seed
            algo = AlgoCls(pts, depot, terrain, **kw)
            order, J, hist, rt, path = algo.run()
            L  = path_length(path)
            Hs = path_height_std(path)
            Tc = path_turn_cost(path)
            algo_results[name] = {
                'J': J, 'hist': hist, 'rt': rt, 'path': path,
                'length': L, 'h_std': Hs, 'turn': Tc,
            }
            print(f"    {name:<8}: J={J:.4f}  L={L:.0f}m  "
                  f"H_std={Hs:.1f}m  Turn={Tc:.3f}  t={rt:.1f}s")

        # 4. 消融实验（5个不同种子取平均，保证结果稳定）
        print(f"    Running ablation ({args.ablation_seeds} seed(s)) ...")
        seed_pool = [args.seed, args.seed+7, args.seed+13, args.seed+21, args.seed+37]
        ABL_SEEDS = seed_pool[:max(1, min(args.ablation_seeds, len(seed_pool)))]
        abl_results = []
        for cfg in ABLATION_CONFIGS:
            Js = []; hists = []
            for sd in ABL_SEEDS:
                algo = IPSO_Ablation(
                    pts, depot, terrain,
                    n_par=40, k_max=args.pso_iter, seed=sd,
                    chaos=cfg['chaos'],
                    adaptive_w=cfg['adaptive_w'],
                    two_opt=cfg['two_opt'],
                )
                J_sd, h_sd = algo.run()
                Js.append(J_sd); hists.append(h_sd)
            J_mean = float(np.mean(Js))
            # 取J最接近均值的那次的历史曲线（代表性曲线）
            best_run = int(np.argmin([abs(j - J_mean) for j in Js]))
            abl_results.append({'name': cfg['name'],
                                 'J': J_mean,
                                 'J_std': float(np.std(Js)),
                                 'hist': hists[best_run]})
            print(f"      {cfg['name']:<22}: J={J_mean:.4f} ± {np.std(Js):.4f}")

        # 5. 保存图表
        prefix = os.path.join(OUT_DIR, f"ch4_S{scene['level']}")
        plot_3d_paths(algo_results, terrain, pts, depot, scene,
                      f"{prefix}_3d_paths.png")
        plot_2d_paths(algo_results, terrain, pts, depot, scene,
                      f"{prefix}_2d_paths.png")
        plot_convergence(algo_results, scene,
                         f"{prefix}_convergence.png")
        plot_metric_table(algo_results, scene,
                          f"{prefix}_metrics.png")
        export_ch4_algorithm_table(algo_results, scene,
                                   f"{prefix}_algorithm_table.png")
        plot_metric_profile(algo_results, scene,
                            f"{prefix}_metric_profile.png")
        plot_ablation(abl_results, scene,
                      f"{prefix}_ablation.png")
        export_ch4_ablation_table(abl_results, scene,
                                  f"{prefix}_ablation_table.png")

    print(f"\n  Figures saved → {OUT_DIR}/")
    print("  Done.\n")


if __name__ == '__main__':
    fair_main()
