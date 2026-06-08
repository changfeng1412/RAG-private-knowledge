# 基于 LangChain + Qwen 私有知识库 RAG 问答系统
## 项目简介
本项目基于 **LangChain**、**Chroma 向量数据库**、**通义千问 Qwen-7B-Chat** 大模型，实现离线私有化 RAG 检索增强问答系统。支持 `TXT/PDF/DOCX` 多格式文档解析、文本分块、向量检索、大模型问答，并提供命令行交互与 FastAPI 接口两种使用方式，可落地于企业内部知识库、智能文档问答场景，有效缓解大模型回答幻觉问题，同时保障私有数据安全。

> 特点：纯本地离线运行、无 Docker 依赖、数据持久化、接口可对接业务系统

## 技术栈
- 编程语言：Python 3.9 ~ 3.11
- 大模型框架：Transformers、Accelerate
- RAG 框架：LangChain、LangChain Community
- 向量数据库：Chroma
- 文档解析：PyPDF、python-docx
- 文本向量化：sentence-transformers
- Web 接口：FastAPI、Uvicorn

## 目录结构
```
rag_system/
├── docs/                # 存放待解析的私有文档（TXT/PDF/DOCX）
├── vector_db/           # Chroma 向量库持久化目录（程序自动生成）
├── qwen-7b-chat/        # Qwen-7B-Chat 大模型目录（手动放入完整模型文件）
├── main_rag.py          # RAG 核心逻辑 + 命令行交互式问答
├── api_server.py        # FastAPI 接口服务文件
└── requirements.txt     # 项目依赖清单
```

## 依赖安装
项目根目录执行以下命令，批量安装所有依赖：
```bash
pip install -r requirements.txt
```

#### requirements.txt 完整内容
```txt

langchain==0.2.10
langchain-chroma==0.1.2
langchain-community==0.2.9
transformers==4.41.2
accelerate==0.31.0
torch==2.3.0
sentence-transformers==2.7.0
pypdf==4.2.0
python-docx==0.8.11
fastapi==0.111.0
uvicorn==0.29.0
```

## 运行指南
### 前置操作
1. 将下载好的完整 Qwen 模型放入 `qwen-7b-chat` 文件夹；
2. 将需要解析的文档（`TXT/PDF/DOCX`）放入 `docs` 文件夹；
3. 确认依赖已全部安装。

### 方式一：命令行交互式问答
适合本地测试、手动问答场景。
```bash
python main_rag.py
```
- 首次运行：加载文档 → 文本分块 → 生成向量库 → 加载大模型；
- 控制台输入问题即可问答；输入 `q` 退出程序；
- 向量库会持久化，后续启动速度更快。

### 方式二：启动 API 接口服务
适合对接前端、业务系统、第三方调用。
```bash
python api_server.py
```
服务启动后，通过浏览器/Postman/ curl 访问接口：
```
http://127.0.0.1:8000/qa?question=你的问题
```

## 知识库更新方法
当新增、修改、删除文档后，需要重新构建向量库：
1. 删除项目下 `vector_db` 整个文件夹；
2. 更新 `docs` 内的文档；
3. 重新运行程序，自动重新解析文档并生成向量库。

## 核心流程说明
1. **文档加载**：读取 `docs` 目录下多格式文档；
2. **文本预处理**：长文本切块、清洗，避免上下文超长；
3. **向量化存储**：通过 Embedding 模型转为向量，存入 Chroma 向量库并持久化；
4. **检索召回**：用户提问后，将问题向量化，检索 Top3 相似文档块；
5. **大模型问答**：将检索内容 + 问题拼接送入 Qwen 模型，生成精准答案。

## 常见问题与解决方案
1. **显存不足，模型加载失败**
   解决：下载 **Qwen-7B-Chat-Int4/Int8 量化版** 模型，替换原有模型文件夹，代码无需修改。

2. **提示 `trust_remote_code` 相关报错**
   解决：代码中已开启 `trust_remote_code=True`，确认 `transformers` 版本不低于 4.32.0。

3. **文档加载数量为 0**
   解决：检查文件后缀，仅支持 `txt/pdf/docx`；确认文件编码正常，不要放置压缩包、图片等无关文件。

4. **下载模型中断**
   解决：使用 `modelscope` 或 `Git LFS` 方式，支持断点续传，重新执行命令即可继续下载。

5. **接口无法局域网访问**
   解决：`api_server.py` 中 `host="0.0.0.0"` 已开启局域网访问，检查防火墙、端口是否被占用。
