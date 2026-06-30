from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()


data = PyPDFLoader("D:\\Projects\\RAG projects\\AI assistant\\Jatin Jangid.pdf")
docs = data.load()

template = ChatPromptTemplate(
    [("system","you are a AI that check the ats score of the resume and give rate out of 10"),
     ("human","{data}")]
)
llm = ChatMistralAI(
    model="mistral-small-2506",
    
)

prompt = template.format_messages(data=docs)


result = llm.invoke(prompt)

print(result.content)