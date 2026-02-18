from __future__ import annotations

import os
from uuid import uuid4

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader


class RAGService:
    def __init__(self) -> None:
        self.model_provider = os.getenv("MODEL_PROVIDER", "openai").lower()
        self.pinecone_index_name = os.getenv("PINECONE_INDEX_NAME", "rag-chatbot-index")
        self.pinecone_namespace = os.getenv("PINECONE_NAMESPACE", "default")

        self.embeddings = self._get_embeddings()
        self.embedding_dimension = int(
            os.getenv(
                "PINECONE_INDEX_DIMENSION",
                "1024" if self.model_provider == "bedrock" else "3072",
            )
        )
        self.vector_store = self._init_vector_store()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )

    def _init_vector_store(self) -> PineconeVectorStore:
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        indexes = {idx["name"] for idx in pc.list_indexes()}
        if self.pinecone_index_name not in indexes:
            pc.create_index(
                name=self.pinecone_index_name,
                dimension=self.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=os.getenv("PINECONE_CLOUD", "aws"),
                    region=os.getenv("PINECONE_REGION", "us-east-1"),
                ),
            )
        index = pc.Index(self.pinecone_index_name)
        return PineconeVectorStore(
            index=index,
            embedding=self.embeddings,
            namespace=self.pinecone_namespace,
        )

    def upload_pdf(self, file_name: str, file_data) -> int:
        reader = PdfReader(file_data)
        pages_text = [page.extract_text() or "" for page in reader.pages]
        chunks = self.text_splitter.create_documents(
            pages_text,
            metadatas=[{"source": file_name} for _ in pages_text],
        )
        ids = [str(uuid4()) for _ in chunks]
        self.vector_store.add_documents(chunks, ids=ids)
        return len(chunks)

    def answer(self, query: str, chat_history: list[dict[str, str]]) -> tuple[str, list[str]]:
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(query)

        context = "\n\n".join(doc.page_content for doc in docs)
        sources = sorted({doc.metadata.get("source", "unknown") for doc in docs})

        system_prompt = (
            "You are a helpful assistant. Answer using only the provided context. "
            "If context is insufficient, clearly say what is missing."
        )
        history_text = "\n".join(
            f"{item['role'].upper()}: {item['content']}" for item in chat_history[-8:]
        )
        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Chat history:\n{history_text}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

        llm = self._get_chat_model()
        response = llm.invoke(
            [
                ("system", system_prompt),
                ("human", user_prompt),
            ]
        )
        return response.content, sources

    def _get_embeddings(self):
        if self.model_provider == "bedrock":
            return BedrockEmbeddings(
                model_id=os.getenv("BEDROCK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
                region_name=os.getenv("AWS_REGION", "us-east-1"),
            )

        return OpenAIEmbeddings(
            api_key=os.environ["OPENAI_API_KEY"],
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"),
        )

    def _get_chat_model(self):
        if self.model_provider == "bedrock":
            return ChatBedrockConverse(
                model=os.getenv(
                    "BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0"
                ),
                region_name=os.getenv("AWS_REGION", "us-east-1"),
                temperature=0,
            )
        return ChatOpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=0,
        )
