from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# 1. 准备数据（假设是文档片段）
documents = [
    "EAST 装置用于磁约束核聚变实验。",
    "RAG 结合了检索系统和生成模型。",
    "FAISS 是一个高效的相似度检索库。",
    "LSTM 和 Transformer 是常见的深度学习序列模型。",
]

# 2. 加载嵌入模型
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# 3. 文本转向量
doc_embeddings = embedder.encode(documents, convert_to_numpy=True)

# 4. 建立 FAISS 索引
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)  # L2 距离
index.add(doc_embeddings)

# 5. 用户查询
query = "什么是RAG？"
query_embedding = embedder.encode([query], convert_to_numpy=True)

# 6. 检索 Top-k 文档
k = 2
distances, indices = index.search(query_embedding, k)

retrieved_docs = [documents[i] for i in indices[0]]
print("🔎 检索到的文档:", retrieved_docs)

# 7. 拼接上下文，交给生成模型
context = " ".join(retrieved_docs)
prompt = f"根据以下内容回答问题：\n\n{context}\n\n问题：{query}\n回答："

generator = pipeline("text-generation", model="gpt2")  # 可换成更强的 LLM
answer = generator(prompt, max_length=100, do_sample=False)[0]["generated_text"]

print("🤖 最终回答:", answer)
