from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate 

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 128,
        "do_sample": False,
        "repetition_penalty": 1.03,
        "return_full_text": False,
    },
)

prompt = PromptTemplate.from_template ("Say {foo}")
chat_model = ChatHuggingFace(llm=llm)


response = chat_model.invoke(
    "what is bangladesh?"
)

print("\nAI Response:")
print(response.content)