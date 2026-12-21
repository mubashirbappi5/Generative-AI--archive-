from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

texts = [
    "my name is bappi",
    "i am web developer.",
]   

vectors = embeddings.embed_documents(texts)
print(vectors)