from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

print("Loading Qwen model...")

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 128,
        "do_sample": False,
        "repetition_penalty": 1.03,
    },
)

print("Model loaded successfully!")

chat_model = ChatHuggingFace(llm=llm)

response = chat_model.invoke(
    "what is bangladesh?"
)

print("\nAI Response:")
print(response.content)