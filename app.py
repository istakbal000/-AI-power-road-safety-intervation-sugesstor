import streamlit as st
import json
import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file
load_dotenv()

# Function to load interventions from the JSON file
@st.cache_data
def load_interventions(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

# Function to create a vector store from the interventions
@st.cache_resource
def create_vector_store(interventions):
    documents = []
    for intervention in interventions:
        content = f"""Intervention: {intervention['intervention_name']}\nDescription: {intervention['description']}\nRoad Types: {', '.join(intervention['applicable_road_types'])}\nSafety Issues: {', '.join(intervention['safety_issues_addressed'])}\nSpecifications: {intervention['specifications']}"""
        documents.append(Document(page_content=content, metadata={'source': intervention['intervention_id']}))
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store

# Main app layout
st.title("Road Safety Intervention GPT")
st.write("Your AI assistant for recommending road safety interventions based on IRC standards.")

# Load data
interventions = load_interventions('interventions.json')
vector_store = create_vector_store(interventions)

# User inputs
road_type = st.selectbox("Select Road Type:", ["National Highway", "State Highway", "Urban", "Rural"])
safety_issue = st.text_area("Describe the Safety Issue:")
environmental_conditions = st.text_input("Describe the Environmental Conditions (e.g., foggy, heavy rainfall):")

if st.button("Get Recommendations"):
    if not safety_issue:
        st.warning("Please describe the safety issue.")
    else:
        # Prepare the query for the RAG model
        query = f"Road Type: {road_type}. Safety Issue: {safety_issue}. Environmental Conditions: {environmental_conditions}. Recommend a suitable road safety intervention."
        
        # Prepare the retriever and LLM
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", temperature=0.7, convert_system_message_to_human=True)
        retriever = vector_store.as_retriever()

        # Define the prompt template
        template = """Answer the question based only on the following context:
        {context}

        Question: {question}
        """
        prompt = PromptTemplate.from_template(template)

        # Create the RAG chain using LCEL
        rag_chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        # Get the response
        try:
            response = rag_chain.invoke(query)
            st.subheader("Recommended Intervention")
            st.write(response)

            # Optional: Display more details from the source document
            retrieved_docs = retriever.get_relevant_documents(query, k=1)
            if retrieved_docs:
                intervention_id = retrieved_docs[0].metadata['source']
                intervention_details = next((item for item in interventions if item["intervention_id"] == intervention_id), None)
                if intervention_details:
                    st.subheader("Details from Database")
                    st.json(intervention_details)

        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.info("Please ensure your Google API key is set correctly in the .env file.")

# Instructions for the user
st.sidebar.header("How to Use")
st.sidebar.info(
    "1. Select the type of road where the safety issue is observed.\n"
    "2. Describe the safety issue in the text area. Be as specific as possible.\n"
    "3. Mention any relevant environmental conditions.\n"
    "4. Click 'Get Recommendations' to see the AI-powered suggestions."
)
st.sidebar.header("About")
st.sidebar.info("This tool uses a Retrieval-Augmented Generation (RAG) model to recommend road safety interventions based on a knowledge base of IRC standards.")
