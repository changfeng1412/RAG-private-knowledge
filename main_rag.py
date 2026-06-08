import os
from langchain.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# ===================== 全局配置项 =====================
# 文档存放目录
DOC_DIR = "./docs"
# 向量数据库持久化目录
VECTOR_DB_PATH = "./vector_db"
# 本地Qwen大模型路径
MODEL_PATH = "./qwen-7b-chat"
# 文本向量化模型
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ===================== 功能函数 =====================
def load_all_docs(doc_dir):
    """加载目录下 TXT/PDF/DOCX 多格式文档"""
    documents = []
    # 不存在则自动创建文档文件夹
    if not os.path.exists(doc_dir):
        os.makedirs(doc_dir)
        print(f"已创建文档目录：{doc_dir}，请放入文档后重新运行！")
        return documents

    # 遍历文件夹加载不同格式文档
    for file_name in os.listdir(doc_dir):
        file_full_path = os.path.join(doc_dir, file_name)
        if file_name.endswith(".txt"):
            loader = TextLoader(file_full_path, encoding="utf-8")
        elif file_name.endswith(".pdf"):
            loader = PyPDFLoader(file_full_path)
        elif file_name.endswith(".docx"):
            loader = Docx2txtLoader(file_full_path)
        else:
            continue
        documents.extend(loader.load())
    print(f"成功加载文档数量：{len(documents)}")
    return documents


def split_documents(docs):
    """文档文本分割、切块"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "，", " "]
    )
    split_docs = text_splitter.split_documents(docs)
    print(f"文档切块总数：{len(split_docs)}")
    return split_docs


def init_vector_db(split_docs):
    """初始化/加载Chroma向量数据库"""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    # 构建并持久化向量库
    vector_db = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH
    )
    vector_db.persist()
    print("向量数据库构建完成并已持久化")
    return vector_db


def load_qwen_llm():
    """加载本地Qwen模型，构建LLM推理管道"""
    print("正在加载Qwen大模型，请稍等...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True
    )
    # 构建推理流水线
    gen_pipeline = pipeline(
        task="text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.3,
        top_p=0.9
    )
    llm = HuggingFacePipeline(pipeline=gen_pipeline)
    print("Qwen模型加载完成")
    return llm


def build_rag_chain(vector_db, llm):
    """构建RAG检索问答链路"""
    # 配置检索器，召回Top3相关文档块
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    print("RAG问答链路构建完成")
    return qa_chain


# ===================== 全局实例（供接口/命令行共用） =====================
if __name__ != "__main__":
    # 被接口文件导入时，自动初始化全流程
    raw_docs = load_all_docs(DOC_DIR)
    split_docs = split_documents(raw_docs)
    vector_db = init_vector_db(split_docs)
    llm = load_qwen_llm()
    rag_chain = build_rag_chain(vector_db, llm)

# ===================== 命令行交互入口 =====================
if __name__ == "__main__":
    # 初始化全流程
    raw_docs = load_all_docs(DOC_DIR)
    if not raw_docs:
        exit()
    split_docs = split_documents(raw_docs)
    vector_db = init_vector_db(split_docs)
    llm = load_qwen_llm()
    rag_chain = build_rag_chain(vector_db, llm)

    # 交互式问答
    print("\n===== 私有知识库RAG问答系统 =====")
    print("输入问题进行问答，输入 q 退出程序\n")
    while True:
        question = input("请输入问题：")
        if question.strip().lower() == "q":
            print("程序已退出")
            break
        if not question.strip():
            print("问题不能为空，请重新输入！\n")
            continue

        result = rag_chain.invoke({"query": question})
        print(f"AI回答：{result['result']}\n")