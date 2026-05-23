# 信息检索系统 — VSM 多媒体检索

基于**向量空间模型 (VSM)** 的中文多媒体信息检索系统，支持文本和图片双模检索，数据源为博客园 CS/AI 技术文章。

## 系统概览

- **检索模型**：VSM (TF-IDF + 余弦相似度) + BM25
- **分词**：jieba 中文分词 + 88 个 CS 术语自定义词典
- **数据**：博客园 164 篇 CS/AI 中文技术文章（2020—2026 年），含 699 张图片
- **索引**：文本倒排索引 24,320 词条 + 图片倒排索引 2,830 词条
- **界面**：Flask Web，支持 VSM/BM25 双列实时对比

## 快速开始

### 环境要求

- Python 3.9+
- pip

### 安装

```bash
pip install -r requirements.txt
```

### 运行

```bash
# 1. 爬取数据（可选，仓库已包含预爬数据）
python crawler.py

# 2. 构建索引（可选，仓库已包含预建索引）
python indexer.py

# 3. 启动 Web 服务
python app.py

# 4. 浏览器打开
# http://127.0.0.1:5000
```

### 使用方式

1. 打开 `http://127.0.0.1:5000`
2. 输入中文自然语言查询（如 "Transformer 注意力机制"）
3. 选择检索模式：全部 / 仅文本 / 仅图片
4. 选择排序算法：VSM / BM25 / 双列对比
5. 查看结果，勾选相关文档提交人工评价
6. 访问 `/stats` 查看评价统计

## 项目结构

```
├── crawler.py              # 网络爬虫（博客园多源 + 图片下载 + 日期过滤）
├── indexer.py              # 倒排索引构建（jieba 分词 + TF-IDF + 图片索引）
├── searcher.py             # 检索核心（VSM + BM25 + 余弦相似度）
├── app.py                  # Flask Web 服务（搜索 / 评价 / 图片服务）
├── requirements.txt        # Python 依赖
├── templates/
│   ├── index.html          # 搜索首页
│   ├── results.html        # 结果页（文本列表 + 图片网格 + 评价）
│   └── stats.html          # 评价统计页
├── data/
│   ├── documents.json      # 164 篇文档原始数据
│   ├── inverted_index.json # 文本倒排索引
│   ├── image_index.json    # 图片倒排索引
│   ├── evaluations.json    # 人工评价记录
│   └── images/             # 本地缓存的图片文件
└── docs/
    └── 实验报告.md          # 课程实验报告
```

## 模块说明

### crawler.py — 网络爬虫

- 来源：博客园首页 + 8 个 CS 分类页 + 精华区前 35 页
- 过滤：2020 年后 + 60 个 CS/AI 关键词命中 + 正文 ≥ 100 字
- 去重：标题相似度 ≥ 80% 自动合并
- 图片：自动下载到本地，过滤头像/图标/emoji 等非内容图片

### indexer.py — 索引构建

- jieba 精确模式分词 + 中文停用词表过滤
- 倒排索引：term → {doc_id: {tfidf, tf}}（同时存储 TF-IDF 和原始 TF）
- 图片索引：基于图片 alt + 周围上下文文本构建独立倒排索引
- URL 规范化去重

### searcher.py — 检索核心

- **VSM**：TF-IDF 权重 + 余弦相似度排序
- **BM25**：k1=1.2, b=0.75，与 VSM 结果可实时对比
- **图片检索**：独立 VSM 通路，基于图片描述文本匹配

### app.py — Web 服务

- `/` — 搜索首页
- `/search?q=查询&mode=all|text|images&method=vsm|bm25|both` — 检索
- `/evaluate` (POST) — 提交人工评价
- `/stats` — 评价统计
- `/img/<filename>` — 本地图片服务

## 评分要点对照

| 课程要求 | 实现 |
|----------|------|
| ≥100 篇文档 | 164 篇（2020-2026） |
| 开源爬虫 | requests + BeautifulSoup4 |
| 本地存储 | JSON 文件 |
| 倒排索引 | 24,320 词条（JSON） |
| VSM 检索 | TF-IDF + 余弦相似度 |
| 自然语言查询 | 中文 jieba 分词 |
| 相关度排序输出 | 相关度/标题/URL/日期/摘要高亮 |
| 人工评价 | Precision@K + 评价统计 |
| 多媒体检索 | 图片倒排索引 + 图片网格展示 + 图片评价 |
| 算法优化 | BM25 完整实现 + VSM/BM25 双列对比 |
| 可持续性 | 一次爬取多次检索、JSON 无服务器存储、倒排索引降低计算复杂度 |

## License

MIT — 本系统为课程作业，供学习和研究使用。
