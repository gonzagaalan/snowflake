import os
import snowflake.connector
import getpass

os.environ["SNOWFLAKE_ACCOUNT"] = "RMHNYOB-COGNIZANT_APJ"
os.environ["SNOWFLAKE_USER"] = "ALANDS"
#os.environ["SNOWFLAKE_PASSWORD"] = "PWD!@#""
os.environ["SNOWFLAKE_WAREHOUSE"] = "DEV_XS"
os.environ["SNOWFLAKE_DATABASE"] = "CC_CORTEX_SEARCH_DOCS"
os.environ["SNOWFLAKE_SCHEMA"] = "DATA"
os.environ["SNOWFLAKE_PAT"] = ""


# Prompt the user for the TOTP passcode interactively
totp_passcode = getpass.getpass("Enter the current TOTP passcode: ")

# Establish the connection

from langchain_snowflake import create_session_from_pat

session = create_session_from_pat()

from langchain_snowflake import SnowflakeCortexSearchRetriever

# Replace with your actual Cortex Search service
CORTEX_SEARCH_SERVICE = "CC_CORTEX_SEARCH_DOCS.DATA.CC_SEARCH_SERVICE_CS"

retriever = SnowflakeCortexSearchRetriever(
    session=session,
    service_name=CORTEX_SEARCH_SERVICE,
    k=3,  # Number of documents to retrieve
    auto_format_for_rag=True,  # Automatic document formatting
    content_field="TRANSCRIPT_TEXT",  # Extract content from this metadata field
    join_separator="nn",  # Separator used for multiple documents
    fallback_to_page_content=True  # Fall back to page_content if metadata field is empty
)

import textwrap

docs = retriever.get_relevant_documents("bring clinical notes with profile, care plan, charts, and clinical events")

for doc in docs:
    wrapped_text = textwrap.fill(doc.page_content, width=80)
    print(f"{wrapped_text}n{'-' * 120}")


from langchain_snowflake import ChatSnowflake

# Initialize chat model
llm = ChatSnowflake(
    session=session, 
    model="claude-4-sonnet", 
    temperature=0.1, 
    max_tokens=1000
)

from langchain_core.prompts import ChatPromptTemplate

# Create RAG prompt template
rag_prompt = ChatPromptTemplate.from_template("""
           You are an expert chat assistance that generates clinical notes from the CONTEXT provided
           between <context> and </context> tags.
           When ansering the question contained between <question> and </question> tags
           be concise, keep the context writing styles, include on note from each category, and do not hallucinate. 
           If you don´t have the information just say so.
           Only anwer the question if you can extract it from the CONTEXT provideed.
           
           Do not mention the CONTEXT used in your answer.
    
           <context>          
           {prompt_context}
           </context>
           <question>  
           {myquestion}
           </question>
           Answer: 
           """)

from langchain_core.runnables import RunnablePassthrough

# Build RAG chain
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()} | rag_prompt | llm
)

response = rag_chain.invoke("generate 3 clinical notes. Add all available categories in each note. Profile and Pattern notes always at the beginning. Preserve the dates and writing style of sample notes. use one line per category")
print(f"{response.content}")

