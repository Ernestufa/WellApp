import os
import json
import glob
import math
import random
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist


def parse_prn(path):
    """Читает координаты устьев скважин из PRN-файла."""
    wells = {}
    with open(path, encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            wells[parts[0]] = {
                'x': float(parts[1]),
                'y': float(parts[2]),
                'kb': float(parts[3]) if len(parts) > 3 else None,
                'td': float(parts[4]) if len(parts) > 4 else None,
            }
        except ValueError:
            pass
    return wells


def parse_las(path):
    """Читает один LAS-файл. Возвращает dict со средними значениями."""
    try:
        import lasio
    except ImportError:
        raise ImportError("pip install lasio")

    name = os.path.basename(path).replace('.las', '').replace('.LAS', '')

    try:
        las = lasio.read(path)
    except Exception as e:
        print(f"  [!] {name}: {e}")
        return None

    df = las.df().reset_index()
    df.columns = [c.upper() for c in df.columns]
    df = df.replace(-999.25, np.nan)

    def avg(col):
        if col not in df.columns:
            return None
        v = df[col].dropna()
        return round(float(v.mean()), 4) if len(v) > 0 else None

    phie = avg('PHIE')
    if phie is None or np.isnan(phie):
        return None

    so = avg('SO')
    sw = avg('SW')
    if so is None or np.isnan(so):
        so = round(1.0 - sw, 4) if (sw is not None and not np.isnan(sw)) else None
    if so is None:
        return None

    return {
        'name': name,
        'phie': phie,
        'so': so,
        'sw': avg('SW'),
        'gr': avg('GR'),
        'rhob': avg('RHOB'),
        'nphi': avg('NPHI'),
        'dt': avg('DT'),
        'rt': avg('RT'),
        'core_por': avg('CORE_POR'),
        'core_perm': avg('CORE_PERM'),
        'depth_top': round(float(df['DEPT'].min()), 1) if 'DEPT' in df.columns else None,
        'depth_bot': round(float(df['DEPT'].max()), 1) if 'DEPT' in df.columns else None,
    }


def load_all_las(las_dir, prn_data):
    """Читает все .las, привязывает к координатам из PRN."""
    result = []
    seen_names = set()

    paths = sorted(glob.glob(os.path.join(las_dir, '*.las')) +
                   glob.glob(os.path.join(las_dir, '*.LAS')))

    for path in paths:
        data = parse_las(path)
        if data is None:
            continue

        name = data['name']
        if name in seen_names:
            print(f"  [i] {name}: дубликат, пропускаем")
            continue
        seen_names.add(name)

        coords = prn_data.get(name)
        if coords is None:
            print(f"  [i] {name}: нет координат в PRN, пропускаем")
            continue

        result.append({**data, **coords})

    return result


def build_grid(wells, grid_step, margin, max_extrap, so_thr):
    """IDW-интерполяция на регулярную сетку. Возвращает λ-поле и параметры."""
    src_x = np.array([w['x'] for w in wells])
    src_y = np.array([w['y'] for w in wells])
    src_p = np.array([w['phie'] for w in wells])
    src_s = np.array([w['so'] for w in wells])

    x0 = src_x.min() - margin
    x1 = src_x.max() + margin
    y0 = src_y.min() - margin
    y1 = src_y.max() + margin

    xs = np.arange(x0 + grid_step/2, x1, grid_step)
    ys = np.arange(y0 + grid_step/2, y1, grid_step)
    xx, yy = np.meshgrid(xs, ys)
    centers = np.column_stack([xx.ravel(), yy.ravel()])
    nx, ny = len(xs), len(ys)

    src_xy = np.column_stack([src_x, src_y])
    dists = cdist(centers, src_xy)
    dists = np.maximum(dists, 1.0)
    w_mat = 1.0 / (dists ** 2)
    w_mat /= w_mat.sum(axis=1, keepdims=True)

    phie_g = w_mat @ src_p
    so_g = w_mat @ src_s
    min_dst = dists.min(axis=1)

    active = (so_g > so_thr) & (min_dst < max_extrap)

    V = phie_g * so_g * (grid_step ** 2)
    V[~active] = 0.0
    V_max = V.max() if V.max() > 0 else 1.0
    lam_exact = V / V_max

    return nx, ny, (x0, x1, y0, y1), centers, lam_exact, active, phie_g, so_g


def compute_levels_from_exact(lam_exact, active, num_levels):
    """Преобразует точные λ в дискретные уровни 1..num_levels."""
    levels = np.zeros(len(lam_exact), dtype=int)
    for i in range(len(lam_exact)):
        if active[i] and lam_exact[i] > 0.005:
            level = int(lam_exact[i] * (num_levels - 0.01)) + 1
            levels[i] = min(level, num_levels)
    return levels


def build_rle(levels, nx, ny):
    """Run-Length Encoding для уровней."""
    flat = levels.reshape(ny, nx).ravel().tolist()
    rle = []
    i = 0
    while i < len(flat):
        v = int(flat[i])
        c = 1
        while i + c < len(flat) and flat[i + c] == v:
            c += 1
        rle.append([v, c])
        i += c
    return rle


def attach_well_lambdas(wells, centers, lam_exact, active, num_levels):
    """Для каждой скважины находит λ из ближайшего блока."""
    result = []
    for w in wells:
        wx, wy = w['x'], w['y']
        dists = np.sqrt((centers[:, 0] - wx)**2 + (centers[:, 1] - wy)**2)
        idx = int(np.argmin(dists))

        lam_val = float(lam_exact[idx])

        if active[idx] and lam_val > 0.005:
            lam_level = int(lam_val * (num_levels - 0.01)) + 1
            lam_level = min(lam_level, num_levels)
        else:
            lam_level = 0

        entry = {**w}
        entry['lam'] = round(lam_val, 4)
        entry['lam_level'] = lam_level
        entry['grid_block_x'] = round(float(centers[idx, 0]), 1)
        entry['grid_block_y'] = round(float(centers[idx, 1]), 1)
        entry['dist_to_grid'] = round(float(dists[idx]), 1)
        result.append(entry)

    return result


def decode_rle(rle, total):
    """Декодирует RLE в массив уровней."""
    arr = np.zeros(total, dtype=np.int32)
    idx = 0
    for level, count in rle:
        arr[idx:idx + count] = level
        idx += count
    return arr[:total]


def build_grid_from_data(data):
    """Строит массивы координат и λ для всех активных блоков."""
    nx, ny = data['nx'], data['ny']
    bd = data['bounds']
    step = data['step']
    lam_exact = np.array(data['lambda_exact'], dtype=np.float64)

    n_tot = nx * ny
    mask = decode_rle(data['rle'], n_tot)
    active_idx = np.where(mask > 0)[0]

    # bounds = [x0, x1, y0, y1] — bd[0]=x0, bd[2]=y0
    xs = bd[0] + step * 0.5 + step * np.arange(nx)
    ys = bd[2] + step * 0.5 + step * np.arange(ny)
    gx = np.tile(xs, ny)
    gy = np.repeat(ys, nx)

    return lam_exact, gx[active_idx], gy[active_idx]


def compute_c(lam, bx, by, gamma):
    """cᵢⱼ = λⱼ^(1-γ) · rᵢⱼ^γ"""
    dx = bx[:, None] - bx[None, :]
    dy = by[:, None] - by[None, :]
    R = np.sqrt(dx**2 + dy**2)
    R_max = R.max()
    r = R / R_max
    lam_pow = lam ** (1 - gamma)
    c = lam_pow[None, :] * (r ** gamma)
    np.fill_diagonal(c, 0.0)
    return c


def solve_transport(c_mat, n, s, k, wells):
    """Решает транспортную задачу."""
    S_set = set(wells)
    nonS = [j for j in range(n) if j not in S_set]
    nn = len(nonS)
    S = list(wells)
    c_vec = c_mat[np.ix_(S, nonS)].ravel()

    rows_i, cols_i, vals = [], [], []
    for ii in range(s):
        for jj in range(nn):
            rows_i.append(ii)
            cols_i.append(ii * nn + jj)
            vals.append(1.0)
    for jj in range(nn):
        for ii in range(s):
            rows_i.append(s + jj)
            cols_i.append(ii * nn + jj)
            vals.append(1.0)

    b_eq = np.concatenate([np.full(s, float(k - 1)), np.ones(nn)])
    A_sp = coo_matrix((vals, (rows_i, cols_i)), shape=(s + nn, s * nn)).tocsr()

    res = linprog(c_vec, A_eq=A_sp, b_eq=b_eq,
                  bounds=[(0, None)] * (s * nn),
                  method='highs', options={'disp': False})
    return float(res.fun) if res.status == 0 else float('inf'), res


def tn_pdf(y, mu, sig, a, b):
    """PDF усечённого нормального распределения."""
    if y < a or y > b or sig <= 0:
        return 0.0
    phi = math.exp(-((y - mu) / sig) ** 2 / 2) / math.sqrt(2 * math.pi)
    Fb = 0.5 * (1 + math.erf((b - mu) / (sig * math.sqrt(2))))
    Fa = 0.5 * (1 + math.erf((a - mu) / (sig * math.sqrt(2))))
    d = (Fb - Fa) * sig
    return phi / d if d > 0 else 0.0


def mle_truncated_normal(samp, a, b, ng=20):
    """MLE для усечённого нормального распределения."""
    if len(samp) < 2:
        return float(np.mean(samp)), max((b - a) / 4, 1e-6)
    mu_grid = np.linspace(a, b, ng)
    sg_grid = np.linspace((b - a) / 40, (b - a), ng)
    best_mu = float(np.mean(samp))
    best_sg = float(np.std(samp)) + 1e-9
    best_ll = -np.inf
    for mu in mu_grid:
        for sg in sg_grid:
            ll = sum(math.log(max(tn_pdf(y, mu, sg, a, b), 1e-300)) for y in samp)
            if ll > best_ll:
                best_ll, best_mu, best_sg = ll, float(mu), float(sg)
    return best_mu, best_sg


def assign_blocks(c_mat, n, s, k, wells, lp_result=None):
    """Назначает блоки скважинам."""
    assignments = [-1] * n
    S = list(wells)
    S_set = set(wells)
    nonS = [j for j in range(n) if j not in S_set]
    nn = len(nonS)

    for ii, wi in enumerate(S):
        assignments[wi] = ii

    if lp_result is not None and lp_result.status == 0:
        x = lp_result.x.reshape(s, nn)
        for jj, j in enumerate(nonS):
            assignments[j] = int(np.argmax(x[:, jj]))
    else:
        for j in nonS:
            best_i = int(np.argmin([c_mat[S[ii], j] for ii in range(s)]))
            assignments[j] = best_i

    return assignments


def zone_statistics(assignments, wells, lam, bx, by, n, s):
    """Статистика по зонам влияния."""
    stats = []
    for idx, wi in enumerate(wells):
        zone_idx = [j for j in range(n) if assignments[j] == idx]
        zl = lam[zone_idx] if zone_idx else np.array([])
        dists = np.sqrt((bx[zone_idx] - bx[wi])**2 + (by[zone_idx] - by[wi])**2) if len(zone_idx) > 1 else np.array([0.0])
        stats.append({
            "well_id": idx,
            "n_blocks": len(zone_idx),
            "lam_sum": round(float(zl.sum()) if len(zl) else 0, 6),
            "lam_mean": round(float(zl.mean()) if len(zl) else 0, 6),
            "lam_max": round(float(zl.max()) if len(zl) else 0, 6),
            "center_x": float(bx[zone_idx].mean()) if zone_idx else float(bx[wi]),
            "center_y": float(by[zone_idx].mean()) if zone_idx else float(by[wi]),
            "radius": float(dists.mean()),
            "compactness": float(dists.mean() * len(zone_idx)),
        })
    return stats


def run_method(data, s, gamma=0.3, seed=None, e12=0.05, e21=0.05,
                 max_iter=200, min_iter=30, verbose=True):
    """Основная функция метода"""
    t0 = time.time()

    lam, bx, by = build_grid_from_data(data)
    n_raw = len(lam)

    n = (n_raw // s) * s
    lam, bx, by = lam[:n], bx[:n], by[:n]
    k = n // s

    if verbose:
        print(f"[init] n_raw={n_raw} → n={n} (кратно s={s}), k={k} блоков/скв, γ={gamma}")

    c_mat = compute_c(lam, bx, by, gamma)

    flat_nz = c_mat.ravel()
    flat_nz = flat_nz[flat_nz > 0]
    sorted_c = np.sort(flat_nz)
    assign_n = n - s
    y_min = float(sorted_c[:assign_n].sum()) if len(sorted_c) >= assign_n else 0.0
    y_max = float(sorted_c[::-1][:assign_n].sum()) if len(sorted_c) >= assign_n else float(c_mat.max()) * n

    if verbose:
        print(f"[LP]   y_min≈{y_min:.2f}, y_max≈{y_max:.2f}")

    import os as _os
    if seed is None:
        seed = int.from_bytes(_os.urandom(4), "big")
    rng = random.Random(seed)
    best_F = float('inf')
    best_wells = None
    best_lp_res = None
    history = []
    samples = []
    stop_reason = 'max_iter'
    log_delta = 0.0
    A_thr = (1 - e21) / e12
    B_thr = e21 / (1 - e12)

    for it in range(max_iter):
        wells = rng.sample(range(n), s)
        F, lp_res = solve_transport(c_mat, n, s, k, wells)
        if F == float('inf'):
            history.append(best_F if best_F < float('inf') else y_max)
            continue

        improved = F < best_F
        if improved:
            best_F, best_wells, best_lp_res = F, wells, lp_res
            log_delta = 0.0
            if verbose:
                print(f"  iter {it+1}: F*={best_F:.4f}")

        samples.append(F)
        history.append(best_F if best_F < float('inf') else F)

        if best_F < float('inf') and len(samples) >= 5 and not improved and (it + 1) >= min_iter:
            y_m = best_F
            if y_m <= y_min:
                stop_reason = 'optimal_lp'
                break
            f1 = mle_truncated_normal(samples, y_m, y_max)
            f2 = mle_truncated_normal(samples, y_min, y_max)
            p1 = tn_pdf(F, f1[0], f1[1], y_m, y_max)
            p2 = tn_pdf(F, f2[0], f2[1], y_min, y_max)
            ratio = p1 / max(p2, 1e-300)
            log_delta += math.log(max(ratio, 1e-300))
            delta = math.exp(log_delta)
            if delta >= A_thr:
                stop_reason = 'ПКОВ_H1'
                break
            elif delta <= B_thr:
                log_delta = 0.0

    elapsed = time.time() - t0
    if verbose:
        print(f"[done] {it+1} итер, F*={best_F:.4f}, стоп={stop_reason}, время={elapsed:.1f}с")

    assignments = assign_blocks(c_mat, n, s, k, best_wells, best_lp_res)
    zstats = zone_statistics(assignments, best_wells, lam, bx, by, n, s)

    wc = np.array([[bx[wi], by[wi]] for wi in best_wells])
    dm = np.sqrt(((wc[:, None] - wc[None, :]) ** 2).sum(-1))
    np.fill_diagonal(dm, 0)
    triu = dm[np.triu_indices(s, 1)]

    well_distances = {
        "min_distance": float(triu.min()) if len(triu) else 0.0,
        "min_pair": [int(x) for x in np.unravel_index((dm + np.eye(s)*1e12).argmin(), (s, s))],
        "mean_distance": float(triu.mean()) if len(triu) else 0.0,
        "median_distance": float(np.median(triu)) if len(triu) else 0.0,
        "std_distance": float(triu.std()) if len(triu) else 0.0,
        "all_distances": [round(x, 2) for x in triu.tolist()],
        "distance_matrix": [[round(x, 2) for x in row] for row in dm.tolist()],
    }

    opt_wells = sorted([
        {
            "x": float(bx[wi]),
            "y": float(by[wi]),
            "lam": round(float(lam[wi]), 4),
            "so": None,
            "zone_blocks": zstats[ii]["n_blocks"],
            "zone_lam_sum": round(zstats[ii]["lam_sum"], 4),
            "zone_lam_mean": round(zstats[ii]["lam_mean"], 4),
        }
        for ii, wi in enumerate(best_wells)
    ], key=lambda w: -w["lam"])

    return {
        "opt_wells": opt_wells,
        "F_star": round(best_F, 6),
        "y_min_lp": round(y_min, 6),
        "y_max": round(y_max, 6),
        "iterations": len(history),
        "stop_reason": stop_reason,
        "k": k,
        "gamma": gamma,
        "s": s,
        "seed": seed,
        "e12": e12,
        "e21": e21,
        "history": [round(h, 6) for h in history],
        "assignments": assignments,
        "well_distances": well_distances,
        "zone_stats": zstats,
        "_method_info": {
            "description": "COSTA — метод, реализованный на основе статьи",
            "lambda_source": "lambda_exact",
            "c_formula": "c_ij = λ_j^(1-γ) · r_ij^γ",
            "transport": "Т-задача (8)-(11): LP HiGHS (разреженные матрицы)",
            "PKOV": "ф.(12)-(18): усечённое норм., MLE, δ_k",
            "n_blocks_used": n,
            "additional_stats": "well_distances, zone_stats",
        }
    }


def main(las_dir=None, prn_path=None, s_user=None, gamma=None,
         seed=None, max_iter=None, min_iter=None, output_path=None):
    """
    Основной пайплайн: LAS/PRN → λ-поле → метод оптимизации → JSON.
    Все параметры опциональны — при отсутствии используются дефолты.
    Вызывается напрямую (python main.py) или из Flask-сервера (app.py).
    """
    print("=" * 70)
    print("  COSTA — ЕДИНЫЙ ПАЙПЛАЙН: LAS/PRN → λ-поле → метод оптимизации")
    print("  ВСЕ ДАННЫЕ СОХРАНЯЮТСЯ В ОДИН ФАЙЛ: costa_wells_result.json")
    print("=" * 70)

    import os

    # ── Пути к данным: аргумент → переменная окружения → дефолт ─────────────
    LAS_DIR  = las_dir  or os.environ.get("COSTA_LAS_DIR",  "uploads/las")
    PRN_PATH = prn_path or os.environ.get("COSTA_PRN_PATH", "uploads/wells.prn")

    # ── Параметры λ-поля (фиксированные) ─────────────────────────────────────
    GRID_STEP    = 1000    # м — шаг сетки
    MAX_EXTRAP   = 23000   # м — макс. экстраполяция от скважины
    SO_THRESHOLD = 0.15    # нижний порог SO для нефтяной зоны
    GRID_MARGIN  = 2000    # м — отступ сетки за крайними скважинами
    NUM_LEVELS   = 20      # уровней визуализации

    # ── Параметры метода оптимизации: аргумент → дефолт ────────────────────────
    S_USER   = int(s_user)       if s_user   is not None else 10
    GAMMA    = float(gamma)      if gamma    is not None else 0.35
    SEED     = int(seed)         if seed     is not None else None  # None → случайный
    E12      = 0.05
    E21      = 0.05
    MAX_ITER = int(max_iter)     if max_iter is not None else 200
    MIN_ITER = int(min_iter)     if min_iter is not None else 30

    # ── Путь к выходному файлу ────────────────────────────────────────────────
    OUTPUT_PATH = output_path or "costa_wells_result.json"

    # ═══════════════════════════════════════════════════════════════════════

    # ===== ШАГ 1: Чтение PRN =====
    print("\n[1] Загрузка координат скважин из PRN...")
    prn = parse_prn(PRN_PATH)
    print(f"     Загружено скважин: {len(prn)}")

    # ===== ШАГ 2: Чтение LAS =====
    print("\n[2] Загрузка каротажных данных из LAS...")
    wells = load_all_las(LAS_DIR, prn)
    print(f"     Скважин с данными: {len(wells)}")

    if not wells:
        print("[!] Нет данных. Проверьте пути.")
        return

    # ===== ШАГ 3: Построение λ-поля =====
    print(f"\n[3] Построение λ-поля (шаг={GRID_STEP}м, margin={GRID_MARGIN}м, extrap={MAX_EXTRAP}м)...")
    nx, ny, bounds, centers, lam_exact, active, phie_g, so_g = build_grid(
        wells, GRID_STEP, GRID_MARGIN, MAX_EXTRAP, SO_THRESHOLD
    )

    n_blocks = nx * ny
    n_active = active.sum()
    print(f"     {nx}×{ny} = {n_blocks} блоков | активных: {n_active}")
    print(f"     λ: min={lam_exact[active].min():.4f}, max={lam_exact[active].max():.4f}, mean={lam_exact[active].mean():.4f}")

    # ===== ШАГ 4: Вычисление уровней и RLE =====
    lam_levels = compute_levels_from_exact(lam_exact, active, NUM_LEVELS)
    rle = build_rle(lam_levels, nx, ny)
    print(f"     RLE сжатие: {len(rle)} записей вместо {n_blocks} (сжатие в {n_blocks / len(rle):.1f}x)")

    # ===== ШАГ 5: Привязка λ к скважинам =====
    wells_with_lam = attach_well_lambdas(wells, centers, lam_exact, active, NUM_LEVELS)

    # ===== ШАГ 6: Формирование входных данных для метода оптимизации =====
    wells_vis = []
    for w in wells_with_lam:
        wells_vis.append({
            'n': w['name'],
            'x': float(w['x']),
            'y': float(w['y']),
            'kb': w.get('kb'),
            'td': w.get('td'),
            'phie': w.get('phie'),
            'so': w.get('so'),
            'sw': w.get('sw'),
            'gr': w.get('gr'),
            'rhob': w.get('rhob'),
            'nphi': w.get('nphi'),
            'core_por': w.get('core_por'),
            'core_perm': w.get('core_perm'),
            'depth_top': w.get('depth_top'),
            'depth_bot': w.get('depth_bot'),
            'lam': w['lam'],
            'lam_level': w['lam_level'],
            'grid_block_x': w['grid_block_x'],
            'grid_block_y': w['grid_block_y'],
            'dist_to_grid': w['dist_to_grid'],
        })

    # Выводим информацию по разведочным скважинам
    print("\n[Разведочные скважины с привязкой к сетке:]")
    for w in wells_vis:
        marker = "★" if w['lam'] > 0.8 else " "
        print(f"  {marker} {w['n']:8s} X={w['x']:7.0f} Y={w['y']:7.0f}  λ={w['lam']:.4f} (уровень {w['lam_level']}/{NUM_LEVELS})")

    # Данные для метода оптимизации
    map_data = {
        'nx': nx,
        'ny': ny,
        'bounds': [round(v) for v in bounds],
        'step': GRID_STEP,
        'num_levels': NUM_LEVELS,
        'lambda_exact': [round(float(v), 6) for v in lam_exact],
        'lambda_levels': lam_levels.tolist(),
        'rle': rle,
        'wells': wells_vis,
        'n_active': int(n_active),
        'lam_mean': round(float(lam_exact[active].mean()), 4),
        'lam_max': round(float(lam_exact[active].max()), 4),
        'lam_min': round(float(lam_exact[active].min()), 4),
        'n_wells': len(wells_vis),
    }

    # ===== ШАГ 7: Метод оптимизации =====
    print(f"\n[4] Запуск метода оптимизации (s={S_USER}, γ={GAMMA})...")
    result = run_method(
        map_data,
        s=S_USER,
        gamma=GAMMA,
        seed=SEED,
        e12=E12,
        e21=E21,
        max_iter=MAX_ITER,
        min_iter=MIN_ITER,
        verbose=True
    )

    # ===== ШАГ 8: Формирование ЕДИНОГО итогового JSON =====
    output = {
        # Параметры сетки
        "nx": nx,
        "ny": ny,
        "bounds": [round(v) for v in bounds],
        "step": GRID_STEP,
        "num_levels": NUM_LEVELS,

        # λ-поле (точные значения и уровни)
        "lambda_exact": [round(float(v), 6) for v in lam_exact],
        "lambda_levels": lam_levels.tolist(),
        "rle": rle,

        # РАЗВЕДОЧНЫЕ СКВАЖИНЫ (все 16)
        "exploration_wells": wells_vis,

        # РЕКОМЕНДОВАННЫЕ СКВАЖИНЫ (результат метода)
        "opt_wells": result["opt_wells"],

        # Статистика
        "n_active": int(n_active),
        "lam_mean": round(float(lam_exact[active].mean()), 4),
        "lam_max": round(float(lam_exact[active].max()), 4),
        "lam_min": round(float(lam_exact[active].min()), 4),

        # Параметры метода оптимизации
        "s": S_USER,
        "gamma": GAMMA,
        "seed": SEED,
        "k": result["k"],
        "F_star": result["F_star"],
        "y_min_lp": result["y_min_lp"],
        "y_max": result["y_max"],
        "iterations": result["iterations"],
        "stop_reason": result["stop_reason"],
        "history": result["history"],

        # Результаты назначения зон
        "assignments": result["assignments"],
        "zone_stats": result["zone_stats"],
        "well_distances": result["well_distances"],

        # Метаданные
        "_info": {
            "description": "COSTA — полные данные залежи (λ-поле + разведочные скважины + метод оптимизации)",
            "crs": "field coordinates (m), X=Easting, Y=Northing",
            "lambda_formula": "lambda_j = phi_j * SO_j * dA / V_max (IDW, p=2)",
            "active_mask": f"SO_idw > {SO_THRESHOLD} AND dist_to_well < {MAX_EXTRAP} m",
            "grid_step_m": GRID_STEP,
            "num_levels": NUM_LEVELS,
        },
        "_method_info": result["_method_info"]
    }

    # OUTPUT_PATH уже определён выше через аргумент output_path
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False)

    print(f"\n[5] Сохранено: {OUTPUT_PATH}")
    print(f"     Размер JSON: {len(json.dumps(output)) // 1024} KB")
    print(f"     В файле: {len(wells_vis)} разведочных + {len(result['opt_wells'])} рекомендованных скважин")

    # ===== ВЫВОД РЕЗУЛЬТАТОВ =====
    print("\n" + "=" * 70)
    print(f"F* = {result['F_star']:.4f}  |  итераций: {result['iterations']}  |  стоп: {result['stop_reason']}")
    print("\nРЕКОМЕНДУЕМЫЕ СКВАЖИНЫ (координаты в центрах блоков сетки):")
    for i, w in enumerate(result['opt_wells'], 1):
        print(f"  {i:2d}. X={w['x']:.0f} м, Y={w['y']:.0f} м  λ={w['lam']:.4f}  λ̄_зоны={w['zone_lam_mean']:.4f}")

    wd = result['well_distances']
    print(f"\nРАССТОЯНИЯ МЕЖДУ ОПТИМАЛЬНЫМИ СКВАЖИНАМИ:")
    print(f"  Мин: {wd['min_distance']:.0f} м  Среднее: {wd['mean_distance']:.0f} м  Медиана: {wd['median_distance']:.0f} м")
    print("=" * 70)


if __name__ == "__main__":
    main()