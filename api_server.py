from fastapi import FastAPI
import uvicorn
# 从主文件导入已初始化好的RAG链路
from main_rag import rag_chain

# 创建FastAPI应用
app = FastAPI(title="私有知识库RAG接口服务", version="1.0")

@app.get("/qa", summary="RAG问答接口")
def rag_question(question: str):
    """
    知识库问答接口
    :param question: 用户提问
    :return: 问题 + 回答结果
    """
    res = rag_chain.invoke({"query": question})
    return {
        "question": question,
        "answer": res["result"]
    }

if __name__ == "__main__":
    # 启动接口服务，本机+局域网均可访问
    uvicorn.run(app, host="0.0.0.0", port=8000)