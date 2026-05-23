"""
博客园爬虫 - CS/AI 中文技术文章 + 图片提取（多媒体检索）
"""
import requests
import json
import time
import os
import re
from difflib import SequenceMatcher
from bs4 import BeautifulSoup

DATA_DIR = "data"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

CS_AI_KEYWORDS = [
    "人工智能", "AI", "机器学习", "深度学习", "神经网络", "NLP", "自然语言",
    "计算机视觉", "数据挖掘", "算法", "编程", "Python", "代码", "程序员",
    "软件", "架构", "数据库", "SQL", "云计算", "大数据", "区块链",
    "网络安全", "加密", "机器人", "自动化", "物联网", "Transformer",
    "注意力机制", "GPT", "LLM", "大模型", "Agent", "RAG", "向量",
    "强化学习", "生成式", "AIGC", "Copilot", "Vibe Coding",
    "操作系统", "Linux", "分布式", "微服务", "Docker", "Kubernetes",
    "前端", "后端", "全栈", "开源", "模型", "训练", "推理",
    "分类", "聚类", "回归", "优化", "张量", "卷积", "RNN", "CNN",
    "计算机科学", "信息检索", "知识图谱", "语义", "分词", "Embedding",
    "算法优化", "系统设计", "工程", "编译器", "Git", "DevOps",
    "量子计算", "边缘计算", "数字孪生", "元学习", "联邦学习",
]


def fetch_article_links():
    """从博客园多个来源获取文章链接"""
    all_links = set()
    session = requests.Session()
    session.headers.update(HEADERS)

    print("  抓取首页...")
    try:
        resp = session.get("https://www.cnblogs.com/", timeout=15)
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.select("a[href*='/p/']"):
            href = a.get("href", "")
            if "/p/" in href and "cnblogs.com" in href:
                all_links.add(href)
    except Exception as e:
        print(f"  首页失败: {e}")

    categories = [
        "https://www.cnblogs.com/cate/ai/",
        "https://www.cnblogs.com/cate/108703/",
        "https://www.cnblogs.com/cate/2/",
        "https://www.cnblogs.com/cate/108698/",
        "https://www.cnblogs.com/cate/108701/",
        "https://www.cnblogs.com/cate/108699/",
        "https://www.cnblogs.com/cate/108700/",
        "https://www.cnblogs.com/cate/108704/",
    ]
    for cat_url in categories:
        print(f"  抓取分类: {cat_url.split('/')[-2]}")
        try:
            resp = session.get(cat_url, timeout=15)
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.select("a[href*='/p/']"):
                href = a.get("href", "")
                if "/p/" in href and "cnblogs.com" in href:
                    all_links.add(href)
        except Exception as e:
            print(f"    {cat_url} 失败: {e}")
        time.sleep(0.3)

    for page in range(1, 36):
        url = f"https://www.cnblogs.com/pick/{page}/"
        try:
            resp = session.get(url, timeout=15)
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.select("a[class*=title]"):
                href = a.get("href", "")
                if href and href != "#" and "/p/" in href:
                    all_links.add(href)
        except Exception as e:
            print(f"  pick/{page} 失败: {e}")
        time.sleep(0.3)

    return list(all_links)


def fetch_article_detail(url):
    """获取单篇博客文章 + 图片信息"""
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        resp = session.get(url, timeout=15)
        resp.encoding = "utf-8"
    except Exception:
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    title_el = soup.select_one("#cb_post_title_url, .postTitle, h1.postTitle, h1.post-title")
    title = title_el.get_text(strip=True) if title_el else ""
    if not title:
        return None

    content_el = soup.select_one("#cnblogs_post_body, .postBody, #post_body")
    text = content_el.get_text(strip=True) if content_el else ""
    if len(text) < 100:
        return None

    date_str = ""
    date_el = soup.select_one("#post-date, .postDesc, .postDesc a, time")
    if date_el:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", date_el.get_text(strip=True))
        if m:
            date_str = m.group(1)

    author = ""
    author_el = soup.select_one(".postDesc a, .post-author a")
    if author_el:
        author_text = author_el.get_text(strip=True)
        m = re.match(r"^[^\s]+", author_text)
        if m:
            author = m.group()

    # ===== 图片提取 + 本地下载（多媒体检索核心） =====
    article_id = url.split("/p/")[-1] if "/p/" in url else url
    images = []
    if content_el:
        img_dir = os.path.join(DATA_DIR, "images")
        os.makedirs(img_dir, exist_ok=True)
        for i, img in enumerate(content_el.find_all("img")):
            src = img.get("src", "")
            if not src:
                continue
            # 过滤小图标、avatar 等非内容图片
            skip_patterns = ["avatar", "icon", "logo", "emoji", "smile", "thumb", "spacer",
                             "badge", "button", "arrow", "bg.", "background"]
            if any(p in src.lower() for p in skip_patterns):
                continue
            alt = img.get("alt", "").strip()
            title_attr = img.get("title", "").strip()
            description = alt or title_attr
            if not description:
                parent = img.parent
                if parent:
                    parent_text = parent.get_text(strip=True)
                    if len(parent_text) < 200:
                        description = parent_text

            # 下载图片到本地
            local_path = ""
            if src:
                try:
                    # 补充协议头
                    if src.startswith("//"):
                        src = "https:" + src
                    elif src.startswith("/"):
                        src = "https://www.cnblogs.com" + src
                    img_resp = session.get(src, timeout=10, headers={
                        "Referer": url,
                        "User-Agent": HEADERS["User-Agent"],
                    })
                    if img_resp.status_code == 200 and len(img_resp.content) > 200:
                        ext = ".png"
                        content_type = img_resp.headers.get("Content-Type", "")
                        if "jpeg" in content_type or "jpg" in content_type:
                            ext = ".jpg"
                        elif "gif" in content_type:
                            ext = ".gif"
                        elif "svg" in content_type:
                            ext = ".svg"
                        elif "webp" in content_type:
                            ext = ".webp"
                        url_ext = os.path.splitext(src.split("?")[0])[1].lower()
                        if url_ext in (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".bmp"):
                            ext = url_ext
                        # 安全文件名：去除 / \ # ? & 等特殊字符
                        safe_id = re.sub(r"[/\\#\?\&\%\*\:\|\"<>\s]", "_", article_id)
                        filename = f"{safe_id}_{i}{ext}"
                        local_path = os.path.join(img_dir, filename)
                        with open(local_path, "wb") as f:
                            f.write(img_resp.content)
                        # 验证文件确实写入成功
                        if os.path.getsize(local_path) < 100:
                            os.remove(local_path)
                            local_path = ""
                except Exception:
                    pass

            # 获取周围上下文文本（父级或祖级元素的文本）
            context = ""
            if content_el and img.parent:
                parent = img.parent
                for _ in range(3):  # 向上最多找3层
                    parent_text = parent.get_text(strip=True)
                    if len(parent_text) > len(description):
                        context = parent_text[:300]
                        break
                    parent = parent.parent
                    if parent is None:
                        break

            if src:
                images.append({
                    "src": src,
                    "local": local_path,
                    "alt": description if description else title_attr,
                    "context": context,
                })

    return {
        "id": url.split("/p/")[-1] if "/p/" in url else url,
        "title": title,
        "text": text,
        "url": url,
        "date": date_str,
        "author": author,
        "images": images,
    }


def title_similarity(t1, t2):
    """计算两个标题的相似度（0~1）"""
    return SequenceMatcher(None, t1.lower(), t2.lower()).ratio()


def is_cs_ai_article(title, text):
    combined = (title + " " + text[:200]).lower()
    for kw in CS_AI_KEYWORDS:
        if kw.lower() in combined:
            return True
    return False


def is_recent_article(date_str):
    if not date_str:
        return False
    try:
        return int(date_str[:4]) >= 2020
    except (ValueError, IndexError):
        return False


def deduplicate_by_title(articles, threshold=0.80):
    """按标题相似度去重"""
    result = []
    for a in articles:
        is_dup = False
        for existing in result:
            if title_similarity(a["title"], existing["title"]) >= threshold:
                # 保留图片更多的那个
                if len(a.get("images", [])) > len(existing.get("images", [])):
                    result[result.index(existing)] = a
                is_dup = True
                break
        if not is_dup:
            result.append(a)
    return result


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=" * 50)
    print("博客园爬虫 - CS/AI 中文文章 + 图片提取")
    print("=" * 50)

    print("\n正在收集文章链接...")
    links = fetch_article_links()
    print(f"获取到 {len(links)} 个不重复链接")

    print(f"\n开始获取文章内容（2020+ CS/AI + 图片提取）...")
    articles = []
    skipped_old = 0
    skipped_topic = 0
    total_images = 0
    for i, url in enumerate(links):
        if len(articles) >= 220:
            break
        article = fetch_article_detail(url)
        if not article:
            continue
        if not is_recent_article(article.get("date", "")):
            skipped_old += 1
            continue
        if not is_cs_ai_article(article["title"], article["text"]):
            skipped_topic += 1
            continue
        total_images += len(article.get("images", []))
        articles.append(article)
        if (i + 1) % 20 == 0:
            print(f"  [{i + 1}/{len(links)}] 已获取 {len(articles)} 篇（过滤旧文 {skipped_old}，非CS/AI {skipped_topic}，图片 {total_images}）...")
        time.sleep(0.4)

    # 去重
    before_dedup = len(articles)
    articles = deduplicate_by_title(articles)
    print(f"  标题去重: {before_dedup} → {len(articles)}")

    # 统计图片
    total_img = sum(len(a.get("images", [])) for a in articles)
    articles_with_img = sum(1 for a in articles if a.get("images"))

    print(f"\n最终获取 {len(articles)} 篇有效文章")
    print(f"  含图片文章: {articles_with_img}/{len(articles)}")
    print(f"  图片总数: {total_img}")

    out_path = os.path.join(DATA_DIR, "documents.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
    print(f"已保存至 {out_path}")

    total_chars = sum(len(a["text"]) for a in articles)
    print(f"总字符数: {total_chars}")
    print(f"平均每篇: {total_chars / len(articles):.0f} 字")


if __name__ == "__main__":
    main()
