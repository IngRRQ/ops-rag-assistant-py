"""
Motor RAG minimalista (sin dependencias externas) para documentación operativa.
Autor: Ricardo Ramones (IngRRQ)
Nota:  Documentos 100% sintéticos con fines demostrativos.
Ejecución: python rag_engine.py
"""

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Dict, List, Tuple


STOPWORDS_ES = {
    "a", "al", "algo", "ante", "con", "de", "del", "el", "en", "es", "esta",
    "este", "la", "las", "lo", "los", "me", "mi", "o", "para", "por", "que",
    "quien", "se", "si", "sin", "sobre", "su", "sus", "un", "una", "unas",
    "unos", "y", "como", "cual", "cuanto", "donde",
}


@dataclass
class Documento:
    doc_id: str
    titulo: str
    contenido: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    titulo: str
    texto: str


def tokenizar(texto: str) -> List[str]:
    """Convierte texto a tokens en minúsculas filtrando stopwords básicas."""
    tokens = re.findall(r"[a-záéíóúüñ0-9]+", texto.lower())
    return [t for t in tokens if t not in STOPWORDS_ES and len(t) > 1]


def dividir_en_chunks(
    doc: Documento,
    tamano_palabras: int = 35,
    overlap: int = 8,
) -> List[Chunk]:
    """Divide un documento en fragmentos con solapamiento para no cortar contexto."""
    palabras = doc.contenido.split()
    if not palabras:
        return []

    if len(palabras) <= tamano_palabras:
        return [
            Chunk(
                chunk_id=f"{doc.doc_id}-C1",
                doc_id=doc.doc_id,
                titulo=doc.titulo,
                texto=" ".join(palabras),
            )
        ]

    paso = max(1, tamano_palabras - overlap)
    chunks: List[Chunk] = []
    inicio = 0
    indice = 1

    while inicio < len(palabras):
        fin = inicio + tamano_palabras
        segmento = " ".join(palabras[inicio:fin])
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}-C{indice}",
                doc_id=doc.doc_id,
                titulo=doc.titulo,
                texto=segmento,
            )
        )
        if fin >= len(palabras):
            break
        inicio += paso
        indice += 1

    return chunks


class IndiceRAG:
    """Índice vectorial TF-IDF con búsqueda por similitud coseno y grounding."""

    def __init__(self, documentos: List[Documento]) -> None:
        self.chunks: List[Chunk] = []
        for doc in documentos:
            self.chunks.extend(dividir_en_chunks(doc))

        self.idf: Dict[str, float] = {}
        self.vectores_chunks: List[Dict[str, float]] = []
        self._construir_indice()

    def _construir_indice(self) -> None:
        n_docs = len(self.chunks)
        if n_docs == 0:
            return

        frecuencia_doc: Counter = Counter()
        tokens_por_chunk: List[List[str]] = []

        for chunk in self.chunks:
            tokens = tokenizar(f"{chunk.titulo} {chunk.texto}")
            tokens_por_chunk.append(tokens)
            for termino in set(tokens):
                frecuencia_doc[termino] += 1

        # IDF suavizado para evitar divisiones por cero y pesos negativos
        self.idf = {
            termino: math.log((1 + n_docs) / (1 + df)) + 1.0
            for termino, df in frecuencia_doc.items()
        }

        self.vectores_chunks = [self._vectorizar(tokens) for tokens in tokens_por_chunk]

    def _vectorizar(self, tokens: List[str]) -> Dict[str, float]:
        if not tokens:
            return {}
        conteo = Counter(tokens)
        total = len(tokens)
        return {
            termino: (freq / total) * self.idf[termino]
            for termino, freq in conteo.items()
            if termino in self.idf
        }

    @staticmethod
    def _similitud_coseno(v1: Dict[str, float], v2: Dict[str, float]) -> float:
        if not v1 or not v2:
            return 0.0
        comunes = set(v1.keys()) & set(v2.keys())
        dot = sum(v1[k] * v2[k] for k in comunes)
        norma1 = math.sqrt(sum(val * val for val in v1.values()))
        norma2 = math.sqrt(sum(val * val for val in v2.values()))
        if norma1 == 0.0 or norma2 == 0.0:
            return 0.0
        return dot / (norma1 * norma2)

    def buscar(
        self,
        pregunta: str,
        top_k: int = 2,
        umbral_minimo: float = 0.12,
    ) -> List[Tuple[Chunk, float]]:
        vector_q = self._vectorizar(tokenizar(pregunta))
        puntuaciones = [
            (chunk, self._similitud_coseno(vector_q, vector_c))
            for chunk, vector_c in zip(self.chunks, self.vectores_chunks)
        ]
        filtrados = [(c, s) for c, s in puntuaciones if s >= umbral_minimo]
        filtrados.sort(key=lambda item: item[1], reverse=True)
        return filtrados[:top_k]


def construir_prompt_rag(pregunta: str, resultados: List[Tuple[Chunk, float]]) -> str:
    """Genera el prompt anclado a evidencia listo para enviar a un LLM (Vertex AI / LangChain / API)."""
    bloque_contexto = "\n\n".join(
        f"[{chunk.doc_id} | {chunk.titulo} | score={score:.2f}]\n{chunk.texto}"
        for chunk, score in resultados
    )
    return (
        "INSTRUCCIONES DE SISTEMA:\n"
        "- Responde ÚNICAMENTE con información presente en el CONTEXTO.\n"
        "- Cita el identificador del documento entre corchetes, por ejemplo [SOP-DES-02].\n"
        "- Si el contexto no contiene la respuesta, responde exactamente: "
        "'No hay evidencia suficiente en la base documental.'\n\n"
        f"CONTEXTO:\n{bloque_contexto}\n\n"
        f"PREGUNTA DEL USUARIO:\n{pregunta}"
    )


def responder_consulta(indice: IndiceRAG, pregunta: str) -> None:
    print("=" * 72)
    print(f"PREGUNTA: {pregunta}")
    resultados = indice.buscar(pregunta)

    if not resultados:
        print("RESULTADO: No hay evidencia suficiente en la base documental (abstención segura).")
        return

    print("\nFRAGMENTOS RECUPERADOS:")
    for chunk, score in resultados:
        print(f"  - [{chunk.chunk_id}] {chunk.titulo} (similitud: {score:.2f})")
        print(f"    \"{chunk.texto}\"")

    prompt = construir_prompt_rag(pregunta, resultados)
    print("\nPROMPT LISTO PARA LLM (Vertex AI / LangChain / API):")
    print(prompt)


def main() -> None:
    # Base documental sintética de un centro de distribución
    documentos = [
        Documento(
            doc_id="SOP-REC-01",
            titulo="Protocolo de Recepción Nocturna",
            contenido=(
                "Toda recepción nocturna debe validarse contra la orden de compra antes de liberar "
                "el camión. La tolerancia máxima de diferencia en unidades es del 2 por ciento. "
                "Cualquier merma, daño de embalaje o faltante debe registrarse como recepción con "
                "observación y notificarse al coordinador antes de cerrar el turno."
            ),
        ),
        Documento(
            doc_id="SOP-DES-02",
            titulo="Estándares de Despacho y Productividad",
            contenido=(
                "La meta operativa estándar de despacho es de 160 cajas por hora por cuadrilla. "
                "Las rutas de retail con apertura temprana tienen prioridad de carga sobre "
                "reposición interna. Antes de despachar cada vehículo se debe verificar el "
                "checklist de precinto y temperatura."
            ),
        ),
        Documento(
            doc_id="POL-TUR-03",
            titulo="Registro de Turnos con Cruce de Medianoche",
            contenido=(
                "El Turno A opera desde las 22:00 hasta las 06:00 horas. Aunque la jornada "
                "cruza medianoche, todas las operaciones se imputan a la fecha de inicio del "
                "turno para evitar distorsiones en los KPIs diarios y en el cálculo de horas."
            ),
        ),
    ]

    indice = IndiceRAG(documentos)

    # 1. Consulta con evidencia clara
    responder_consulta(indice, "¿Cuál es la meta de cajas por hora en despacho?")
    # 2. Consulta sobre caso borde operativo
    responder_consulta(indice, "¿Cómo se imputa un turno que cruza medianoche?")
    # 3. Consulta fuera de dominio (prueba anti-alucinación)
    responder_consulta(indice, "¿Cuál es la receta tradicional de pizza napolitana?")


if __name__ == "__main__":
    main()
