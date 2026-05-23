"""
Flask Web 界面 - 中文多媒体检索 + 人工评价
"""
import json
import os
import re
from flask import Flask, render_template, request, jsonify, send_from_directory
from searcher import Searcher

app = Flask(__name__)
DATA_DIR = "data"
EVAL_FILE = os.path.join(DATA_DIR, "evaluations.json")
IMG_DIR = os.path.join(DATA_DIR, "images")

searcher = None


def get_searcher():
    global searcher
    if searcher is None:
        searcher = Searcher()
    return searcher


def load_evaluations():
    if os.path.exists(EVAL_FILE):
        with open(EVAL_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_evaluations(evals):
    with open(EVAL_FILE, "w", encoding="utf-8") as f:
        json.dump(evals, f, ensure_ascii=False, indent=2)


def highlight_match(text, query_terms, max_len=300):
    escaped = [re.escape(t) for t in query_terms if len(t) >= 2]
    if not escaped:
        return text[:max_len]
    pattern = "(" + "|".join(escaped) + ")"
    highlighted = re.sub(pattern, r"<mark>\1</mark>", text[:max_len])
    return highlighted


@app.route("/img/<path:filename>")
def serve_image(filename):
    """提供本地缓存的图片"""
    return send_from_directory(IMG_DIR, filename)


@app.route("/")
def index():
    s = get_searcher()
    return render_template("index.html",
                           total_docs=s.N,
                           total_imgs=s.img_index["M"] if s.img_index else 0)


@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    mode = request.args.get("mode", "all")  # all / text / images
    method = request.args.get("method", "vsm")  # vsm / bm25 / both
    if not query:
        return render_template("index.html", error="请输入查询内容")

    top_k = int(request.args.get("top", 20))
    s = get_searcher()

    try:
        all_results = s.search(query, top_k=top_k)
    except Exception as e:
        return render_template("index.html", error=f"检索出错: {str(e)}")

    query_terms = s.tokenize_query(query)

    # 图片本地路径转换
    for r in all_results["images"]:
        if r["src"] and not r["src"].startswith("http"):
            r["src"] = f"/img/{os.path.basename(r['src'])}"

    # 高亮文本结果
    for r in all_results["text"]:
        r["highlighted"] = highlight_match(r["text_preview"], query_terms)
    for r in all_results["text_bm25"]:
        r["highlighted"] = highlight_match(r["text_preview"], query_terms)

    evaluations = load_evaluations()

    # 选择文本检索方法
    if method == "bm25":
        text_results = all_results["text_bm25"]
    elif method == "both":
        text_results = all_results["text"]  # VSM 为主, BM25 对比显示
    else:
        text_results = all_results["text"]

    return render_template(
        "results.html",
        query=query,
        mode=mode,
        method=method,
        text_results=text_results,
        bm25_results=all_results["text_bm25"],
        img_results=all_results["images"],
        total_docs=s.N,
        total_imgs=s.img_index["M"] if s.img_index else 0,
        evaluations=evaluations,
    )


@app.route("/evaluate", methods=["POST"])
def evaluate():
    data = request.get_json()
    query = data.get("query", "").strip()
    relevant_docs = set(data.get("relevant", []))
    displayed_count = data.get("displayed", 0)

    if not query:
        return jsonify({"status": "error", "message": "查询为空"})

    evaluations = load_evaluations()
    existing = False
    for ev in evaluations:
        if ev["query"] == query:
            ev["relevant"] = list(relevant_docs)
            ev["displayed"] = displayed_count
            ev["total_relevant_in_top"] = len(relevant_docs)
            existing = True
            break

    if not existing:
        evaluations.append({
            "query": query,
            "relevant": list(relevant_docs),
            "displayed": displayed_count,
            "total_relevant_in_top": len(relevant_docs),
        })

    save_evaluations(evaluations)
    precision = len(relevant_docs) / displayed_count if displayed_count > 0 else 0

    return jsonify({
        "status": "ok",
        "precision": round(precision, 4),
        "relevant_count": len(relevant_docs),
        "displayed": displayed_count,
    })


@app.route("/stats")
def stats():
    s = get_searcher()
    evaluations = load_evaluations()

    total_precision = 0
    for ev in evaluations:
        d = ev.get("displayed", 10)
        r = ev.get("total_relevant_in_top", 0)
        ev["precision"] = round(r / d, 4) if d > 0 else 0
        total_precision += ev["precision"]

    avg_precision = total_precision / len(evaluations) if evaluations else 0

    return render_template(
        "stats.html",
        evaluations=evaluations,
        avg_precision=round(avg_precision, 4),
        total_queries=len(evaluations),
        total_docs=s.N,
        total_terms=len(s.terms),
        total_imgs=s.img_index["M"] if s.img_index else 0,
    )


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
