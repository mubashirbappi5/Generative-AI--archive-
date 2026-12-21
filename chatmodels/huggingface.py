import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1-0528",
    
)
model = ChatHuggingFace(llm=llm)
model_response = model.invoke("who are you?")

print(model_response.content)