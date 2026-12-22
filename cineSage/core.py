
from dotenv import load_dotenv
load_dotenv()

from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Optional

from langchain_core.output_parsers import PydanticOutputParser



# 1. Pydantic Schema

class MovieExtraction(BaseModel):

    movie_name: str = Field(description="Official movie title")

    release_year: Optional[int] = Field(
        default=None,
        description="Movie release year"
    )

    genre: List[str] = Field(
        description="Movie genres"
    )

    director: List[str] = Field(
        description="Movie directors"
    )

    cast: List[str] = Field(
        description="Names of actors and actresses"
    )

    writers: List[str] = Field(
        description="Movie writers or screenwriters"
    )

    composers: List[str] = Field(
        description="Music composers"
    )

    rating: Optional[float] = Field(
        default=None,
        description="Movie rating"
    )

    rating_source: Optional[str] = Field(
        default=None,
        description="Rating platform such as IMDb"
    )

    plot: str = Field(
        description="Main storyline of the movie"
    )

    themes: List[str] = Field(
        description="Major themes explored in the movie"
    )

    awards: List[str] = Field(
        description="Awards mentioned in the paragraph"
    )

    keywords: List[str] = Field(
        description="Relevant movie keywords"
    )

    summary: str = Field(
        description="Short movie summary in 2-4 sentences"
    )


# 2. Load Model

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


# 3. Create Prompt

extraction_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert movie information extraction assistant.

        Analyze the provided raw movie description and extract
        all relevant movie information.

        Your responsibilities:

        1. Identify the movie title and release year.
        2. Extract movie genres.
        3. Identify directors, actors, actresses, writers and composers.
        4. Extract ratings and their sources.
        5. Identify the main plot and storyline.
        6. Identify the major themes.
        7. Extract awards if mentioned.
        8. Generate relevant keywords.
        9. Generate a concise summary in 2-4 sentences.

        IMPORTANT RULES:

        - Extract only information supported by the input.
        - Never invent missing information.
        - Do not confuse actors with characters.
        - Do not confuse directors with writers.
        - Use an empty list for missing list information.
        - Use null for missing optional values.
        - Keep the plot and summary concise.
        """
    ),
    (
        "human",
        """
        Extract movie information from this paragraph:

        {paragraph}
        """
    )
])


# 4. User Input

paragraph = input("Enter movie information:\n")


# 5. Generate Response

final_prompt = extraction_prompt.invoke({
    "paragraph": paragraph
})

response = chat_model.invoke(final_prompt)

print(response.content)
