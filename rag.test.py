from app.rag.multi_source_rag import MultiSourceRAG
qustion = "门诊空间的防火规范"
keywords = ["门诊","防火"]
rag = MultiSourceRAG()
recall = rag.search(qustion,keywords)
print(recall)

