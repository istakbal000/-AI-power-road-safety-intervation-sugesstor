# Road Safety Intervention GPT

## 1. Overview

This project is a web-based AI assistant designed to recommend road safety interventions based on Indian Road Congress (IRC) standards. It utilizes a Retrieval-Augmented Generation (RAG) model to provide contextually relevant and accurate suggestions. The application is built with Streamlit, providing an intuitive user interface for interacting with the AI.

Users can input details such as road type, specific safety issues, and environmental conditions. The AI then queries a specialized knowledge base to recommend the most appropriate intervention, along with detailed specifications.

## 2. Features

- **Interactive UI**: A simple and user-friendly web interface built with Streamlit.
- **Dynamic Recommendations**: Get AI-powered suggestions tailored to specific road and safety conditions.
- **Knowledge Base**: Recommendations are grounded in a knowledge base of IRC standards loaded from `interventions.json`.
- **Detailed Information**: View the complete details of a recommended intervention directly from the source data.

## 3. Technology Stack

The core of this application is its RAG pipeline, implemented using Python and the following key libraries:

- **Web Framework**: Streamlit
- **LLM Orchestration**: LangChain
- **Generative Model**: Google Gemini (`gemini-2.0-flash-exp`)
- **Embeddings Model**: Hugging Face `all-MiniLM-L6-v2`
- **Vector Store**: FAISS (CPU version)
- **Environment Management**: python-dotenv

## 4. Setup and Installation

Follow these steps to set up the project locally.

### Prerequisites

- Python 3.8 or higher
- `pip` package manager

### Installation Steps

1.  **Clone the Repository** (or download the project files).

2.  **Create a Virtual Environment**:
    It's highly recommended to use a virtual environment to manage dependencies.
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies**:
    Install all the required Python packages using the `requirements.txt` file.
    ```bash
    pip install -r requirements.txt
    ```

## 5. Configuration

The application requires a Google API key to access the Gemini model.

1.  **Obtain a Google API Key**:
    - Go to [Google AI Studio](https://aistudio.google.com/app/apikey).
    - Create a new API key.

2.  **Create a `.env` file**:
    In the root directory of the project, create a file named `.env`.

3.  **Add the API Key to `.env`**:
    Open the `.env` file and add your API key in the following format:
    ```
    GOOGLE_API_KEY='YOUR_GOOGLE_AI_API_KEY'
    ```

## 6. How to Run the Application

Once the dependencies are installed and the `.env` file is configured, you can run the Streamlit application with the following command:

```bash
streamlit run app.py
```

This will start a local web server, and you can access the application in your browser at the displayed URL (usually `http://localhost:8501`).

## 7. Project Structure

```
.gpttool/
├── .env                  # Stores environment variables like API keys (not version controlled)
├── app.py                # Main application script with Streamlit UI and RAG logic
├── interventions.json    # Knowledge base containing road safety intervention data
├── requirements.txt      # List of Python dependencies
└── README.md             # This technical document
```

## 8. How It Works: The RAG Pipeline

The application's core logic is a Retrieval-Augmented Generation (RAG) chain built with LangChain:

1.  **Load Data**: Interventions are loaded from `interventions.json`.
2.  **Create Vector Store**: The text data from the interventions is converted into numerical vectors (embeddings) using the `HuggingFaceEmbeddings` model. These embeddings are stored in a FAISS vector store, which allows for fast and efficient similarity searches.
3.  **User Query**: The user's inputs (road type, safety issue, etc.) are formatted into a single query string.
4.  **Retrieve**: The FAISS vector store is used as a `retriever`. It finds the most relevant documents (interventions) from the knowledge base that match the user's query.
5.  **Augment**: The retrieved documents are combined with the original query into a prompt template. This provides the LLM with the necessary context to answer the question accurately.
6.  **Generate**: The augmented prompt is sent to the Google Gemini model (`ChatGoogleGenerativeAI`), which generates a final, human-readable recommendation.
