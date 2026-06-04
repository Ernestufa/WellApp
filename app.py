import os
import json
import time
import uuid
import shutil
import threading
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, abort, Response

# ── импортируем наш пайплайн
from main import main as run_pipeline

app = Flask(__name__, static_folder="static")
app.config["JSON_AS_ASCII"] = False   # кириллица без \uXXXX escape
app.config["JSONIFY_MIMETYPE"] = "application/json; charset=utf-8"

# ── директории
UPLOAD_DIR  = Path("uploads")     # временные загруженные файлы
RESULTS_DIR = Path("results")     # история результатов
STATIC_DIR  = Path("static")      # index.html и статика
IMAGES_DIR  = Path("images")      # иконки и изображения
UPLOAD_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)

# ── разрешённые расширения
LAS_EXTENSIONS = {".las", ".LAS"}
PRN_EXTENSIONS = {".prn", ".PRN", ".csv", ".CSV"}

# ── глобальное состояние текущего расчёта
_run_state = {
    "running":    False,
    "run_id":     None,
    "started_at": None,
    "log":        [],       # строки вывода из main()
    "error":      None,
    "result_path": None,
}
_run_lock = threading.Lock()


@app.route("/")
def index():
    """Отдаёт Costa_map.html."""
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/images/<path:filename>")
def serve_image(filename):
    """Отдаёт файлы из папки images/ (иконка приложения и др.)."""
    return send_from_directory(IMAGES_DIR, filename)


@app.route("/upload", methods=["POST"])
def upload_files():
    """
    Принимает мультипарт-запрос с файлами:
      - las_files  : один или несколько .las файлов
      - prn_file   : один .prn/.csv файл с координатами устьев

    Сохраняет в uploads/las/ и uploads/wells.prn.
    Возвращает JSON с числом принятых LAS и путём к PRN.
    """
    if "las_files" not in request.files:
        return jsonify({"error": "Поле las_files обязательно"}), 400

    las_dir = UPLOAD_DIR / "las"
    las_dir.mkdir(exist_ok=True)

    # Очищаем предыдущую загрузку
    for f in las_dir.glob("*"):
        f.unlink()

    las_files = request.files.getlist("las_files")
    saved_las = []
    for f in las_files:
        if Path(f.filename).suffix not in LAS_EXTENSIONS:
            continue
        dest = las_dir / Path(f.filename).name
        f.save(dest)
        saved_las.append(f.filename)

    if not saved_las:
        return jsonify({"error": "Не найдено ни одного .las файла"}), 400

    # PRN / координаты
    prn_path_out = str(UPLOAD_DIR / "wells.prn")
    if "prn_file" in request.files:
        prn_f = request.files["prn_file"]
        if Path(prn_f.filename).suffix in PRN_EXTENSIONS:
            prn_f.save(prn_path_out)
        else:
            return jsonify({"error": "prn_file должен быть .prn или .csv"}), 400
    else:
        # Если PRN не загружен — проверяем что он уже есть
        if not Path(prn_path_out).exists():
            return jsonify({
                "error": "Файл координат (prn_file) не загружен и не найден в uploads/"
            }), 400

    return jsonify({
        "ok": True,
        "las_count": len(saved_las),
        "las_files": saved_las,
        "prn_path":  prn_path_out,
        "message":   f"Загружено {len(saved_las)} LAS-файлов",
    })


def _run_in_background(run_id: str, las_dir: str, prn_path: str,
                       s: int, gamma: float, seed,  # None → случайный
                       max_iter: int, min_iter: int,
                       result_path: str):
    """Выполняется в отдельном потоке, чтобы не блокировать HTTP."""
    import io, sys

    # Перехватываем stdout из main()
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf

    error = None
    try:
        run_pipeline(
            las_dir=las_dir,
            prn_path=prn_path,
            s_user=s,
            gamma=gamma,
            seed=seed,
            max_iter=max_iter,
            min_iter=min_iter,
            output_path=result_path,
        )
    except Exception as e:
        error = str(e)
    finally:
        sys.stdout = old_stdout

    log_lines = buf.getvalue().splitlines()

    with _run_lock:
        _run_state["running"]     = False
        _run_state["log"]         = log_lines
        _run_state["error"]       = error
        _run_state["result_path"] = result_path if not error else None

    # Сохраняем в историю
    if not error and Path(result_path).exists():
        meta = {
            "run_id":     run_id,
            "timestamp":  datetime.now().isoformat(),
            "s":          s,
            "gamma":      gamma,
            "seed":       seed,
            "max_iter":   max_iter,
            "min_iter":   min_iter,
            "result_file": result_path,
        }
        # Дополняем мета из результата
        try:
            with open(result_path) as f:
                res = json.load(f)
            meta["F_star"]     = res.get("F_star")
            meta["iterations"] = res.get("iterations")
            meta["stop_reason"] = res.get("stop_reason")
        except Exception:
            pass

        meta_path = RESULTS_DIR / f"{run_id}_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)


@app.route("/optimize", methods=["POST"])
def optimize():
    """
    Принимает JSON:
      { "s": 12, "gamma": 0.35, "max_iter": 200, "min_iter": 30 }

    Запускает пайплайн в фоновом потоке.
    Немедленно возвращает { "run_id": "...", "status": "started" }.
    Прогресс отслеживается через GET /status.
    """
    with _run_lock:
        if _run_state["running"]:
            return jsonify({
                "error": "Расчёт уже выполняется",
                "run_id": _run_state["run_id"]
            }), 409

    # Проверяем что файлы загружены
    las_dir  = str(UPLOAD_DIR / "las")
    prn_path = str(UPLOAD_DIR / "wells.prn")
    if not Path(las_dir).exists() or not list(Path(las_dir).glob("*.las")):
        return jsonify({"error": "LAS-файлы не загружены. Сначала вызовите POST /upload"}), 400
    if not Path(prn_path).exists():
        return jsonify({"error": "PRN-файл не загружен. Сначала вызовите POST /upload"}), 400

    # Параметры из запроса
    body     = request.get_json(silent=True) or {}
    s        = int(body.get("s",        12))
    gamma    = float(body.get("gamma",  0.35))
    seed     = None  # всегда случайный
    max_iter = int(body.get("max_iter", 200))
    min_iter = int(body.get("min_iter", 30))

    # Валидация
    if not (1 <= s <= 100):
        return jsonify({"error": "s должно быть от 1 до 100"}), 400
    if not (0.0 < gamma < 1.0):
        return jsonify({"error": "gamma должна быть в диапазоне (0, 1)"}), 400

    run_id      = str(uuid.uuid4())[:8]
    result_path = str(RESULTS_DIR / f"{run_id}_result.json")
    Path("results").mkdir(exist_ok=True)

    with _run_lock:
        _run_state.update({
            "running":     True,
            "run_id":      run_id,
            "started_at":  time.time(),
            "log":         [],
            "error":       None,
            "result_path": None,
        })

    t = threading.Thread(
        target=_run_in_background,
        args=(run_id, las_dir, prn_path, s, gamma, seed,
              max_iter, min_iter, result_path),
        daemon=True,
    )
    t.start()

    return jsonify({
        "ok":     True,
        "run_id": run_id,
        "status": "started",
        "params": {"s": s, "gamma": gamma,
                   "max_iter": max_iter, "min_iter": min_iter},
    })


@app.route("/status")
def status():
    """
    Возвращает текущее состояние расчёта.
    Фронтенд вызывает этот маршрут каждые 2 с (polling).
    """
    with _run_lock:
        state = dict(_run_state)

    elapsed = None
    if state["started_at"]:
        elapsed = round(time.time() - state["started_at"], 1)

    return jsonify({
        "running":    state["running"],
        "run_id":     state["run_id"],
        "elapsed_s":  elapsed,
        "log":        state["log"][-20:],   # последние 20 строк вывода
        "error":      state["error"],
        "ready":      not state["running"] and state["result_path"] is not None,
    })


@app.route("/data")
def get_data():
    """
    Возвращает результат последнего успешного запуска.
    Costa_map.html вызывает этот маршрут при загрузке страницы.
    """
    with _run_lock:
        result_path = _run_state.get("result_path")

    if result_path and Path(result_path).exists():
        with open(result_path, encoding='utf-8') as f:
            data = json.load(f)
            return Response(
                json.dumps(data, ensure_ascii=False),
                mimetype='application/json; charset=utf-8'
            )

    # Если нет результата в памяти — ищем последний в results/
    meta_files = sorted(RESULTS_DIR.glob("*_meta.json"), key=os.path.getmtime)
    if meta_files:
        with open(meta_files[-1], encoding='utf-8') as f:
            meta = json.load(f)
        result_path = meta.get("result_file")
        if result_path and Path(result_path).exists():
            with open(result_path, encoding='utf-8') as f:
                data = json.load(f)
                return Response(
                    json.dumps(data, ensure_ascii=False),
                    mimetype='application/json; charset=utf-8'
                )

    return jsonify({"error": "Результатов нет. Загрузите данные и запустите оптимизацию."}), 404


@app.route("/history")
def history():
    """Список всех прошлых запусков с метаданными."""
    meta_files = sorted(RESULTS_DIR.glob("*_meta.json"),
                        key=os.path.getmtime, reverse=True)
    runs = []
    for mf in meta_files:
        try:
            with open(mf) as f:
                runs.append(json.load(f))
        except Exception:
            pass
    return jsonify(runs)


@app.route("/results/<run_id>")
def get_result(run_id: str):
    """Результат конкретного запуска по run_id."""
    result_path = RESULTS_DIR / f"{run_id}_result.json"
    if not result_path.exists():
        abort(404, f"Результат {run_id} не найден")
    with open(result_path, encoding='utf-8') as f:
        data = json.load(f)
        return Response(
            json.dumps(data, ensure_ascii=False),
            mimetype='application/json; charset=utf-8'
        )


if __name__ == "__main__":
    print("=" * 60)
    print("  Веб-приложение: оптимизация размещения скважин")
    print("  Открыть в браузере: http://localhost:5000")
    print("=" * 60)



    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)