"""
VSM + BM25 检索模块 - 文本 + 图片双模（多媒体）
"""
import json
import math
import os
import re
import jieba

DATA_DIR = "data"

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


class Searcher:
    def __init__(self, index_path=None, img_index_path=None):
        if index_path is None:
            index_path = os.path.join(DATA_DIR, "inverted_index.json")
        if img_index_path is None:
            img_index_path = os.path.join(DATA_DIR, "image_index.json")

        with open(index_path, "r", encoding="utf-8") as f:
            self.index = json.load(f)
        self.N = self.index["N"]
        self.avgdl = self.index.get("avgdl", 1.0)
        self.terms = self.index["terms"]
        self.docs = self.index["docs"]

        self.img_index = None
        if os.path.exists(img_index_path):
            with open(img_index_path, "r", encoding="utf-8") as f:
                self.img_index = json.load(f)

    def tokenize_query(self, query):
        words = jieba.cut(query, cut_all=False)
        result = []
        for w in words:
            w = w.strip()
            if len(w) < 2:
                continue
            if re.match(
                r"^[\d\.\-\+\%\,\;\:\!\?\(\)\[\]\{\}\'\"\、\。\，\；\：\！\？"
                r"\（\）\《\》\「\」\【\】\“\”\…\—\~\`\@\#\$\%\^\&\*\/\s]+$",
                w,
            ):
                continue
            result.append(w)
        return result

    def _tfidf_weight(self, posting_data):
        """从索引 posting 中提取 TF-IDF 权重（兼容新旧格式）"""
        if isinstance(posting_data, dict):
            return posting_data.get("tfidf", posting_data.get("tf", 0))
        return posting_data  # 兼容旧格式 float

    def _raw_tf(self, posting_data):
        """从索引 posting 中提取原始词频（兼容新旧格式）"""
        if isinstance(posting_data, dict):
            return posting_data.get("tf", 0)
        return 0

    def _compute_cosine(self, query_terms, terms_index, N_items):
        """VSM 余弦相似度"""
        query_tf = {}
        for t in query_terms:
            query_tf[t] = query_tf.get(t, 0) + 1

        query_weights = {}
        for t, freq in query_tf.items():
            if t in terms_index:
                idf = terms_index[t]["idf"]
                query_weights[t] = (freq / len(query_terms)) * idf if query_terms else 0

        if not query_weights:
            return []

        query_norm = math.sqrt(sum(w * w for w in query_weights.values()))
        if query_norm == 0:
            return []

        scores = [0.0] * N_items
        for term, q_weight in query_weights.items():
            for item_idx_str, post_data in terms_index[term]["postings"].items():
                scores[int(item_idx_str)] += q_weight * self._tfidf_weight(post_data)

        return scores, query_norm

    def search_text(self, query, top_k=20):
        """VSM (TF-IDF + 余弦相似度) 文本检索"""
        query_terms = self.tokenize_query(query)
        result = self._compute_cosine(query_terms, self.terms, self.N)
        if not result:
            return []
        scores, query_norm = result

        results = []
        for idx, score in enumerate(scores):
            if score > 0:
                doc_norm = self.docs[idx]["norm"]
                cosine = score / (query_norm * doc_norm) if doc_norm > 0 else 0.0
                results.append((cosine, idx))

        results.sort(key=lambda x: x[0], reverse=True)
        return self._format_text_results(results[:top_k], "VSM")

    def search_text_bm25(self, query, top_k=20, k1=1.2, b=0.75):
        """BM25 文本检索（算法优化对比）"""
        query_terms = self.tokenize_query(query)
        if not query_terms:
            return []

        query_tf = {}
        for t in query_terms:
            query_tf[t] = query_tf.get(t, 0) + 1

        scores = [0.0] * self.N
        for term, qf in query_tf.items():
            if term not in self.terms:
                continue
            idf = self.terms[term]["idf"]
            for doc_idx_str, post_data in self.terms[term]["postings"].items():
                di = int(doc_idx_str)
                tf = self._raw_tf(post_data)
                if tf <= 0:
                    continue
                dl = self.docs[di]["length"]
                # BM25 公式
                tf_part = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / self.avgdl))
                scores[di] += idf * tf_part

        results = []
        for idx, score in enumerate(scores):
            if score > 0:
                results.append((score, idx))

        results.sort(key=lambda x: x[0], reverse=True)
        return self._format_text_results(results[:top_k], "BM25")

    def _format_text_results(self, items, method):
        output = []
        for score, idx in items:
            doc = self.docs[idx]
            output.append({
                "rank": len(output) + 1,
                "score": round(score, 6),
                "type": "text",
                "method": method,
                "title": doc["title"],
                "url": doc["url"],
                "date": doc.get("date", ""),
                "author": doc.get("author", ""),
                "text_preview": doc["text_preview"],
                "doc_id": idx,
                "image_count": doc.get("image_count", 0),
            })
        return output

    def search_images(self, query, top_k=20):
        """图片 VSM 检索"""
        if self.img_index is None or self.img_index.get("M", 0) == 0:
            return []

        query_terms = self.tokenize_query(query)
        result = self._compute_cosine(
            query_terms, self.img_index["terms"], self.img_index["M"]
        )
        if not result:
            return []
        scores, query_norm = result

        results = []
        for img_id, score in enumerate(scores):
            if score > 0:
                img = self.img_index["images"][img_id]
                img_norm = img.get("norm", 1.0)
                cosine = score / (query_norm * img_norm) if img_norm > 0 else 0.0
                results.append((cosine, img_id))

        results.sort(key=lambda x: x[0], reverse=True)

        output = []
        for score, img_id in results[:top_k]:
            img = self.img_index["images"][img_id]
            img_src = img.get("local") or img["src"]
            output.append({
                "rank": len(output) + 1,
                "score": round(score, 6),
                "type": "image",
                "src": img_src,
                "alt": img.get("alt", ""),
                "description": img.get("description", ""),
                "doc_title": img.get("doc_title", ""),
                "article_url": img.get("article_url", ""),
                "date": img.get("date", ""),
                "img_id": img_id,
            })
        return output

    def search(self, query, top_k=20):
        """混合检索：VSM 文本 + BM25 文本 + 图片"""
        text_vsm = self.search_text(query, top_k=top_k)
        text_bm25 = self.search_text_bm25(query, top_k=top_k)
        img_results = self.search_images(query, top_k=top_k)
        return {
            "text": text_vsm,
            "text_bm25": text_bm25,
            "images": img_results,
        }
