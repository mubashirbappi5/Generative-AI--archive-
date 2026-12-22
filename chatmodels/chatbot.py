
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage , AIMessage

print("Loading Qwen model...")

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

chat_model = ChatHuggingFace(llm=llm)

system_message = SystemMessage(
    content="You are a helpful Funny AI assistant. Answer clearly and accurately."
)

context_message = [
    system_message,

]

print("Model loaded successfully!")
print("----------------------- Our Chatbot -----------------------")

while True:
    prompt = input("\nYou: ")

    if prompt.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break


    context_message.append(HumanMessage(content=prompt))

    
   

    response = chat_model.invoke(context_message)

   
    context_message.append(AIMessage(content=response.content))

    print("Bot:", response.content) 
    print("\n--- Conversation History ---")

    for message in context_message:
       print(f"{message.type}: {message.content}")

    print("----------------------------")





