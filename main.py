import sys

from google import genai

from pathlib import Path

from google.genai import types

from dotenv import load_dotenv

from enum import StrEnum
from langchain.agents import create_agent
from langchain.tools import tool
from pgvector import Vector
from pgvector.psycopg import register_vector

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAI

import os
import psycopg

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATABASE_URL = os.environ['DATABASE_URL'] 
CHAT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """Ты AI SAAS помошник, твоя задача - помогать пользователям с их вопросами. 
                   Брать информацию только из предоставленных документов.
                   Если информации недостаточно, ты в режиме отладнки, обоснуй причину твоего ответа и предоставь проблему."""

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768

class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIVAL_QUERY"

def embed(texts: list[str], task_type: EmbeddingTaskType):
    with genai.Client(api_key= os.environ['GEMINI_API_KEY']) as client:
        response = client.models.embed_content(
            model = EMBEDDING_MODEL,
            contents=texts,
            config = types.EmbedContentConfig(
                output_dimensionality=DIMENSIONS,
                task_type= task_type

            )
        )
    return [embedding.values for embedding in response.embeddings]

def get_context(question: str):
    search_results = search(question)
    return [{"id": id, "content": content} for id, content, _ in search_results]

def answer(question: str, llm: ChatGoogleGenerativeAI):
    context = get_context(question)
    return llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("user", f"Вопрос от пользователя: {question}, Контекст: {context}")
    ]).text

def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*.md")
    doc_texts = [path.read_text(encoding="utf-8") for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
            id SERIAL PRIMARY KEY,
            content TEXT NOT NULL,
            embedding vector({DIMENSIONS}) NOT NULL
            )
            """)
        register_vector(conn)

        vectors = embed(texts = doc_texts, task_type= "RETRIEVAL_DOCUMENT")

        for text, vector in zip(doc_texts, vectors):
            conn.execute(
            "INSERT INTO chunks (content, embedding) VALUES (%s, %s)",
            (text, Vector(vector))
            )

def search(question: str, top_k: int = 3):
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        question_vector = embed(texts=[question], task_type= "RETRIEVAL_QUERY")[0]
        results = conn.execute(f"""
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            ORDER BY distance
            LIMIT %s
        """, (Vector(question_vector), top_k)).fetchall()

    return results

@tool 
def search_base(question: str):
    """Инструмент для поиска информации в базе данных."""
    return get_context(question)


def main():

    llm = ChatGoogleGenerativeAI(
            model=CHAT_MODEL, api_key = os.environ['GEMINI_API_KEY']
        )
    
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы.")
        return 

    if "search" in sys.argv:
        question = input("Введите вопрос (или 'exit' для выхода): ")
        for id, content, distance in search(question):
            print(f"ID: {id} | Distance: {distance:.4f}\nContent: {content}\n")

    if "agent" in sys.argv:
            agent = create_agent(
                model = llm,
                tools = [search_base],
                system_prompt = SYSTEM_PROMPT + \
                    "Перед ответом пользователя, можешь вопспользоваться инструнтом поиска информации \
                    в базе данных (search_base) для поиска информации в базе данных. \
                    Ты в режиме отладки и общаешься с разработчиком, если ты не можешь выполнить вопрос, то предоставь проблему'"
            )
                
    while True:
        question = input("Введите вопрос (или 'exit' для выхода): ")
        if agent in sys.argv:
            response = agent.invoke({"messages": [{"role": "user", "content": question}]})
            print(response.text)
        else:
            print(answer(question, llm))

if __name__ == "__main__":
    main()