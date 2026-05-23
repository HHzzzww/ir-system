"""
倒排索引构建模块 - jieba 中文分词 + TF-IDF + 图片索引（多媒体检索）
"""
import json
import math
import os
import re
import jieba

DATA_DIR = "data"

# 为 jieba 添加 CS/AI 英文术语，防止被错误切分
CS_ENGLISH_TERMS = [
    "Transformer", "GPT", "BERT", "LLM", "Agent", "RAG", "MCP", "AIGC",
    "Copilot", "Docker", "Kubernetes", "K8s", "DevOps", "Linux",
    "Python", "JavaScript", "SQL", "NoSQL", "MongoDB", "PostgreSQL",
    "MySQL", "Redis", "Git", "GitHub", "REST", "API", "GraphQL",
    "HTTP", "HTTPS", "TCP", "IP", "SSL", "TLS", "OAuth", "JWT",
    "Webpack", "Vite", "Node.js", "React", "Vue", "Angular",
    "TensorFlow", "PyTorch", "Keras", "scikit-learn", "XGBoost",
    "CNN", "RNN", "LSTM", "GRU", "GAN", "VAE", "ResNet", "VGG",
    "SVM", "PCA", "t-SNE", "SGD", "Adam", "ReLU", "Softmax",
    "OpenCV", "NLTK", "spaCy", "Word2Vec", "GloVe", "BERT",
    "ChatGPT", "Claude", "Gemini", "Copilot", "AIGC", "SDK",
    "AWS", "Azure", "GCP", "CI/CD", "SDK", "API", "SDK",
    "AES", "RSA", "SHA", "MD5", "JSON", "XML", "CSV", "YAML",
]
for term in CS_ENGLISH_TERMS:
    jieba.add_word(term)

STOP_WORDS = set([
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
    "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
    "所", "为", "所以", "因为", "但是", "然而", "而且", "虽然", "如果",
    "可以", "这个", "那个", "这些", "那些", "什么", "怎么", "怎样",
    "哪", "吗", "啊", "呢", "吧", "哦", "嗯", "哈", "呀",
    "与", "及", "或", "并", "从", "被", "把", "让", "给", "向", "对",
    "以", "之", "其", "能", "将", "等", "各", "每", "某", "该", "本",
    "但", "而", "且", "因", "则", "又", "再", "更", "最",
    "已", "还", "便", "只", "才", "刚", "正",
    "年", "月", "日", "时", "分", "秒", "种", "类", "如", "像",
    "中", "大", "小", "多", "少", "来", "去", "做", "用", "使",
    "包括", "例如", "以及", "或者", "不同", "通过",
    "进行", "使用", "需要", "可能", "能够", "应该", "已经",
    "目前", "主要", "一般", "一定", "经过", "比较", "基本", "根据",
    "对于", "关于", "由于", "为了", "除了", "按照", "随着",
    "具有", "成为", "认为", "表示", "提供", "发展",
    "开始", "发生", "产生", "出现", "实现", "应用", "研究", "问题",
    "方面", "情况", "过程", "方法", "方式", "关系", "作用", "结果",
    "影响", "系统", "技术", "领域", "部分", "内容",
    "另外", "此外", "同时", "最后", "首先", "其次", "接着", "然后",
    "则", "即", "似", "若", "虽", "然", "所", "每", "各", "何",
    "于", "亦", "非", "无", "至", "当", "谓",
    "因此", "所以", "但是", "然而", "不仅", "而且",
    "一些", "很多", "非常", "十分", "相当", "特别",
    "不要", "不能", "不会", "不可", "不足",
    "不过", "不仅", "不如", "不管", "不论",
    "我们", "你们", "他们", "她们", "它们", "自己", "别人",
    "这里", "那里", "哪里", "怎样", "这样", "那样",
    "其实", "当然", "自然", "显然", "尤其",
    "甚至", "以及", "及其", "与之", "与之相比",
    "一点", "一下", "一些", "一种", "一样", "一般",
    "一起", "一直", "一定", "一方面", "另一方面",
    "一个", "两个", "三个", "第一", "第二", "第三",
    "种种", "等等", "什么", "哪", "那么", "这么",
    "可以", "可能", "需要", "必须", "能够",
    "现在", "以后", "以前", "时候", "时间",
    "东西", "事情", "情况", "问题", "方法", "方式",
])


def tokenize(text):
    """jieba 中文分词 + 去停用词 + 过滤无效 token"""
    words = jieba.cut(text, cut_all=False)
    result = []
    for w in words:
        w = w.strip()
        if len(w) < 2:
            continue
        if w in STOP_WORDS:
            continue
        if re.match(
            r"^[\d\.\-\+\%\,\;\:\!\?\(\)\[\]\{\}\'\"\、\。\，\；\：\！\？"
            r"\（\）\《\》\「\」\【\】\“\”\…\—\~\`\@\#\$\%\^\&\*\/\s]+$",
            w,
        ):
            continue
        if re.match(r"^[a-zA-Z]{1,2}$", w):
            continue
        result.append(w)
    return result


def build_inverted_index(documents):
    """构建文本倒排索引 + TF-IDF"""
    N = len(documents)
    term_doc_tf = {}
    doc_lengths = []

    for idx, doc in enumerate(documents):
        tokens = tokenize(doc["text"])
        doc_len = len(tokens)
        doc_lengths.append(doc_len)

        tf_map = {}
        for t in tokens:
            tf_map[t] = tf_map.get(t, 0) + 1

        for term, freq in tf_map.items():
            if term not in term_doc_tf:
                term_doc_tf[term] = {}
            normalized_tf = freq / doc_len if doc_len > 0 else 0
            term_doc_tf[term][str(idx)] = round(normalized_tf, 6)

        if (idx + 1) % 50 == 0:
            print(f"  文本索引: {idx + 1}/{N} 篇...")

    term_idf = {}
    for term, postings in term_doc_tf.items():
        df = len(postings)
        term_idf[term] = round(math.log((N - df + 0.5) / (df + 0.5) + 1.0), 6)

    # 保存原始 TF 和 TF-IDF 权重（用于 BM25 + VSM 对比）
    avgdl = sum(doc_lengths) / N if N > 0 else 0
    doc_raw_tfs = [{} for _ in range(N)]  # 每个文档的原始词频

    for term, postings in term_doc_tf.items():
        idf = term_idf[term]
        for doc_idx, normalized_tf in postings.items():
            di = int(doc_idx)
            raw_freq = round(normalized_tf * doc_lengths[di])
            doc_raw_tfs[di][term] = raw_freq
            postings[doc_idx] = {
                "tfidf": round(normalized_tf * idf, 6),
                "tf": raw_freq,
            }

    doc_norms = [0.0] * N
    for term, postings in term_doc_tf.items():
        for doc_idx_str, data in postings.items():
            doc_idx = int(doc_idx_str)
            w = data["tfidf"]
            doc_norms[doc_idx] += w * w
    doc_norms = [round(math.sqrt(n), 6) for n in doc_norms]

    docs_meta = []
    for idx, doc in enumerate(documents):
        docs_meta.append({
            "id": doc["id"],
            "title": doc["title"],
            "url": doc["url"],
            "date": doc.get("date", ""),
            "author": doc.get("author", ""),
            "norm": doc_norms[idx],
            "length": doc_lengths[idx],
            "text_preview": doc["text"][:300],
            "image_count": len(doc.get("images", [])),
        })

    index = {
        "N": N,
        "avgdl": round(avgdl, 6),
        "terms": {},
        "docs": docs_meta,
    }
    for term, postings in term_doc_tf.items():
        index["terms"][term] = {
            "df": len(postings),
            "idf": term_idf[term],
            "postings": postings,
        }

    return index


def build_image_index(documents):
    """构建图片倒排索引 — 基于图片描述文本（多媒体检索）"""
    N = len(documents)
    term_img_tf = {}
    img_meta = []  # 全局图片列表

    for doc_idx, doc in enumerate(documents):
        for img_idx, img in enumerate(doc.get("images", [])):
            # 图片描述：alt + context（周围文本） + 文章标题（fallback）
            parts = []
            alt = img.get("alt", "").strip()
            if alt:
                parts.append(alt)
            ctx = img.get("context", "").strip()
            if ctx:
                parts.append(ctx)
            img_text = " ".join(parts)
            if len(img_text) < 5:
                img_text = doc["title"]  # 回退

            tokens = tokenize(img_text)
            if not tokens:
                continue

            img_id = len(img_meta)
            img_meta.append({
                "img_id": img_id,
                "doc_id": doc_idx,
                "doc_title": doc["title"],
                "src": img["src"],
                "local": img.get("local", ""),
                "alt": img.get("alt", ""),
                "description": img_text,
                "article_url": doc["url"],
                "date": doc.get("date", ""),
            })

            # TF for this image
            tf_map = {}
            for t in tokens:
                tf_map[t] = tf_map.get(t, 0) + 1

            for term, freq in tf_map.items():
                if term not in term_img_tf:
                    term_img_tf[term] = {}
                normalized_tf = freq / len(tokens) if tokens else 0
                term_img_tf[term][str(img_id)] = round(normalized_tf, 6)

        if (doc_idx + 1) % 50 == 0:
            print(f"  图片索引: {doc_idx + 1}/{N} 篇...")

    M = len(img_meta)
    if M == 0:
        return {"M": 0, "terms": {}, "images": []}

    term_idf = {}
    for term, postings in term_img_tf.items():
        df = len(postings)
        term_idf[term] = round(math.log((M - df + 0.5) / (df + 0.5) + 1.0), 6)

    for term, postings in term_img_tf.items():
        idf = term_idf[term]
        for img_id_str, tf in postings.items():
            postings[img_id_str] = round(tf * idf, 6)

    img_norms = [0.0] * M
    for term, postings in term_img_tf.items():
        for img_id_str, weight in postings.items():
            img_id = int(img_id_str)
            img_norms[img_id] += weight * weight
    img_norms = [round(math.sqrt(n), 6) for n in img_norms]

    for i, img in enumerate(img_meta):
        img["norm"] = img_norms[i]

    img_index = {"M": M, "terms": {}, "images": img_meta}
    for term, postings in term_img_tf.items():
        img_index["terms"][term] = {
            "df": len(postings),
            "idf": term_idf[term],
            "postings": postings,
        }

    return img_index


def normalize_url(url):
    """URL 规范化去重：去掉参数、fragment、末尾斜杠"""
    # 去除 fragment
    url = url.split("#")[0]
    # 去除常见跟踪参数
    url = re.sub(r"\?utm[^?]*$", "", url)
    url = re.sub(r"\?spm[^?]*$", "", url)
    url = re.sub(r"\?from[^?]*$", "", url)
    # 统一协议
    url = url.replace("http://", "https://")
    # 去除末尾斜杠
    url = url.rstrip("/")
    return url


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    doc_path = os.path.join(DATA_DIR, "documents.json")
    print(f"加载文档: {doc_path}")
    with open(doc_path, "r", encoding="utf-8") as f:
        documents = json.load(f)
    print(f"共 {len(documents)} 篇文档")

    # URL 规范化去重
    seen_urls = {}
    deduped = []
    for doc in documents:
        norm = normalize_url(doc["url"])
        if norm not in seen_urls:
            seen_urls[norm] = True
            deduped.append(doc)
    if len(deduped) < len(documents):
        print(f"URL 去重: {len(documents)} → {len(deduped)}")
        documents = deduped

    # 初始化 jieba
    print(f"jieba 已加载 {len(CS_ENGLISH_TERMS)} 个自定义CS术语")

    # 文本倒排索引
    print("\n=== 构建文本倒排索引 ===")
    text_index = build_inverted_index(documents)
    print(f"  文档: {text_index['N']}, 词条: {len(text_index['terms'])}")

    text_path = os.path.join(DATA_DIR, "inverted_index.json")
    with open(text_path, "w", encoding="utf-8") as f:
        json.dump(text_index, f, ensure_ascii=False)
    print(f"  已保存: {text_path}")

    # 图片倒排索引
    print("\n=== 构建图片倒排索引 ===")
    img_index = build_image_index(documents)
    print(f"  图片: {img_index['M']}, 词条: {len(img_index['terms'])}")

    img_path = os.path.join(DATA_DIR, "image_index.json")
    with open(img_path, "w", encoding="utf-8") as f:
        json.dump(img_index, f, ensure_ascii=False)
    print(f"  已保存: {img_path}")

    print("\n索引构建全部完成！")


if __name__ == "__main__":
    main()
