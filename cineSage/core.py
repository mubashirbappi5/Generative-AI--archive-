
from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 512,
        "do_sample": False,
        "repetition_penalty": 1.03,
        "return_full_text": False,
    },
)

chat_model = ChatHuggingFace(llm=llm)

extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an intelligent AI assistant specialized in
        information extraction and text summarization.

        Analyze the paragraph and extract:

        1. Main Topic and Category
        2. Key Information
        3. Important Entities (People, Organizations, Locations)
        4. Category-specific Details
        5. Important Facts
        6. Relevant Keywords
        7. Quick Summary (2-4 sentences)

        Rules:
        - Only extract information supported by the paragraph.
        - Never invent or assume missing information.
        - Use clear headings and bullet points.
        - Avoid unnecessary explanations.
        - Keep the output concise and readable.
        """
    ),
    (
        "human",
        "Analyze the following paragraph:\n\n{paragraph}"
    )
])

paragraph = """
Interstellar is a visually stunning science fiction epic
directed by Christopher Nolan. Released in 2014, the film
stars Matthew McConaughey, Anne Hathaway, Jessica Chastain
and Michael Caine.
"""

messages = extraction_prompt.format_messages(
    paragraph=paragraph
)

response = chat_model.invoke(messages)

print(response.content)
