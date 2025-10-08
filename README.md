# [NexusAI] 📈

An AI-powered research assistant that scrapes content from multiple news articles and websites, allowing you to ask complex questions and receive summarized answers with cited sources.

---

## About The Project



This tool was built to streamline the process of online research. Instead of manually reading through multiple articles, you can simply provide their URLs, and the application will create a searchable knowledge base. Using a powerful open-source language model (Llama 3.1), it can then understand and answer nuanced questions based *only* on the content of the provided sources.

This project demonstrates a complete, modern RAG (Retrieval-Augmented Generation) pipeline using a free, high-performance tech stack.

---

## Key Features

* **Multi-URL Processing:** Ingests and processes content from up to three different web URLs simultaneously.
* **AI-Powered Q&A:** Leverages the Llama 3.1 language model via the high-speed Groq API to understand and answer complex questions.
* **Source Citation:** Reliably returns the original source documents that were used to generate the answer, ensuring verifiability.
* **Advanced Retrieval:** Implements strategies like MMR (Maximal Marginal Relevance) to ensure diverse and relevant information is retrieved, even from messy web pages.
* **Interactive Web UI:** Built with Streamlit for a simple and intuitive user experience.

---

## Tech Stack

This project was built using the following technologies and libraries:

* **Core Framework:** [Streamlit](https://streamlit.io/)
* **AI Orchestration:** [LangChain](https://www.langchain.com/)
* **Language Model (LLM):** Llama 3.1 via the [Groq API](https://groq.com/)
* **Embeddings Model:** `all-MiniLM-L6-v2` via [Hugging Face Sentence-Transformers](https://huggingface.co/sentence-transformers)
* **Vector Store:** [FAISS](https://github.com/facebookresearch/faiss) (Facebook AI Similarity Search) for efficient local similarity search.
* **Data Handling:**
    * `UnstructuredURLLoader` for scraping generic web pages.
    * `WikipediaLoader` for optimized scraping of Wikipedia articles.
* **Environment Management:** `python-dotenv` for securely managing API keys.

---

## How It Works

The application follows a classic RAG pipeline:

1.  **Load:** The content from the user-provided URLs is scraped and loaded as text documents.
2.  **Split:** The documents are broken down into smaller, manageable chunks.
3.  **Embed & Store:** Each chunk is converted into a numerical vector using the Hugging Face embedding model. These vectors are then stored in a local FAISS vector index. This entire index is saved to a `.pkl` file for persistence.
4.  **Retrieve:** When a user asks a question, the application retrieves the most relevant text chunks from the FAISS index using an MMR search strategy to ensure accuracy and diversity.
5.  **Generate:** The retrieved chunks and the original question are sent to the Llama 3.1 model, which generates a final, comprehensive answer and cites the source documents.

---

## Getting Started

To get a local copy up and running, follow these steps.

### Prerequisites

* Python 3.9+
* A free API key from [Groq](https://console.groq.com/keys)

### Installation

1.  **Clone the repository:**
    ```sh
    git clone [Your Git Repository URL]
    cd [Your Project Folder]
    ```

2.  **Create a virtual environment (recommended):**
    ```sh
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required packages:**
    Create a file named `requirements.txt` and add the following lines to it. Then, run the installation command.

    **`requirements.txt`:**
    ```
    streamlit
    langchain
    langchain-groq
    langchain-huggingface
    faiss-cpu
    sentence-transformers
    unstructured
    python-dotenv
    wikipedia
    ```

    **Installation command:**
    ```sh
    pip install -r requirements.txt
    ```

4.  **Set up your API Key:**
    * Create a file named `.env` in the root of your project folder.
    * Add your Groq API key to this file:
        ```
        GROQ_API_KEY="gsk_YourActualApiKeyGoesHere"
        ```

### Running the Application

1.  **Launch the Streamlit app from your terminal:**
    ```sh
    streamlit run main.py
    ```

2.  Open your web browser and go to the local URL provided by Streamlit (usually `http://localhost:8501`).
