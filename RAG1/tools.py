##this tool is what agent going to use to collect the information

from .indexing import vector_store
from langchain.tools import tool


last_retrieved_context=[]

@tool

def collection_info(query:str) -> str:
        """
            Search the PDF knowledge base and teturn the relevant information
            for the user's question
        """

        global last_retrieved_context

        docs = vector_store.similarity_search(query, k=2)


        # save the real retrieved chunks
        last_retrieved_context = [doc.page_content for doc in docs]

        return "\n\n".join(last_retrieved_context)

