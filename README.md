# Admin/User RAG Chatbot (LangChain + Pinecone + OpenAI)

This project gives you:
- **Admin login**: upload PDF files.
- **User login**: chat with answers grounded in uploaded PDFs.
- **RAG stack**: LangChain + Pinecone vector DB + OpenAI models.
- **Bedrock-ready deployment path**: deploy container on AWS and optionally switch runtime model provider to Bedrock.

## Tech stack
- Streamlit UI
- SQLite user store (admin/user roles)
- LangChain retriever flow
- Pinecone vector index
- OpenAI embeddings + chat model (default)
- Optional Bedrock embeddings + chat models via `langchain-aws`

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` values:
- `OPENAI_API_KEY`
- `PINECONE_API_KEY`
- index settings
- optional AWS credentials/region

## 2) Run locally

```bash
streamlit run app.py
```

Open `http://localhost:8501`

Default users (from `.env`):
- Admin: `admin@example.com / admin123`
- User: `user@example.com / user123`

## 3) How RAG works
1. Admin uploads one or more PDFs.
2. PDF text is chunked with `RecursiveCharacterTextSplitter`.
3. Chunks are embedded with OpenAI (default) or Bedrock embeddings based on `MODEL_PROVIDER`.
4. Embeddings are upserted to Pinecone.
5. User question retrieves relevant chunks from Pinecone.
6. LangChain prompt composes answer using retrieved context + chat history.

## 4) Deploy on AWS (Bedrock-ready)

> Bedrock itself is a model service, not an app host. Deploy this app as a container on AWS (ECS/App Runner/EC2), and you can keep OpenAI or switch to Bedrock provider.

### Build and run container

```bash
docker build -t rag-admin-user-chatbot .
docker run -p 8501:8501 --env-file .env rag-admin-user-chatbot
```

### Deploy options
- **AWS App Runner**: fastest path for Streamlit container.
- **ECS Fargate**: production grade with ALB and autoscaling.
- **EC2**: simple VM-based deployment.

### Using Bedrock runtime (optional)
If you later want Bedrock model inference:
- Set `MODEL_PROVIDER=bedrock`
- Set `AWS_REGION`, `BEDROCK_MODEL_ID`, and (optionally) `BEDROCK_EMBEDDING_MODEL`
- Set `PINECONE_INDEX_DIMENSION` to match your embedding model output size (defaults to `1024` in Bedrock mode).
- Ensure IAM role has Bedrock invoke permissions.

## 5) Production checklist
- Move auth to Cognito or external identity provider.
- Replace SQLite with RDS.
- Add per-tenant namespaces in Pinecone.
- Add document-level ACL filtering.
- Add audit logs for admin uploads.
- Add rate limits and moderation.
