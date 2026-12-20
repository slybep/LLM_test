from google import genai

from pathlib import Path

from google.genai import types

from dotenv import load_dotenv

from enum import StrEnum

import os

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATABASE_URL = os.environ['DATABASE_URL'] 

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

def index_documents():
    paths = (BASE_DIR / "data" / "docs").glob("*")
    path_texts = [path.read_text() for path in paths]
    