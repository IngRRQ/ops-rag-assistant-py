Qué problema resuelve: consultar procedimientos internos de operaciones evitando alucinaciones (si el score cae bajo 0.12, se abstiene de responder).

Cómo ejecutarlo: python rag_engine.py (Python 3.10+, cero instalaciones externas).

Siguiente iteración (Roadmap): reemplazar el vectorizador TF-IDF por embeddings densos y conectar construir_prompt_rag() a un proveedor LLM mediante adaptador (por ejemplo Vertex AI o LangChain), manteniendo la misma interfaz de recuperación.
