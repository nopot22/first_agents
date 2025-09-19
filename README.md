# AI Agent Explorations with LangGraph

This repository documents my first efforts in creating and understanding AI agents using Python and the powerful LangGraph library. This project serves as a personal learning sandbox to explore agentic workflows, tool usage, and Retrieval-Augmented Generation (RAG) with locally-run language models.

---

## 🤖 Agents Included

This project currently contains two primary agents:

### 1. Drafter Agent (`Drafter.py`)
A conversational agent designed for document creation and editing. The user can interactively provide content, update it, and save the final document to a text file.

* **Core Logic:** A cyclical graph where the agent and its tools interact until the user decides to save the document.
* **Tools:** `update`, `save`

### 2. RAG Agent (`RAG_Agent.py`)
A question-answering agent that uses a local vector store to answer questions about a specific document (`Stock_Market_Performance_2024.pdf`).

* **Core Logic:** A Retrieval-Augmented Generation pipeline where the agent uses a tool to retrieve relevant context from a ChromaDB vector store before generating an answer.
* **Tools:** `retriever_tool`

---

## 🛠️ Core Technologies

* **Framework:** LangGraph & LangChain
* **Language:** Python
* **LLM Serving:** LM Studio (or Ollama) for running local, OpenAI-compatible models.
* **Embeddings:** Hugging Face `bge-small-en-v1.5` for local document embedding.
* **Vector Store:** ChromaDB for creating and storing document embeddings.

---

## 🚀 Getting Started

Follow these instructions to get a copy of the project up and running on your local machine.

### Prerequisites

* Python 3.10+
* Git
* A running local LLM server (like [LM Studio](https://lmstudio.ai/) or [Ollama](https://ollama.com/)) serving a model at `http://localhost:1234/v1`.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/YourUsername/YourRepoName.git](https://github.com/YourUsername/YourRepoName.git)
    cd YourRepoName
    ```

2.  **(Recommended) Create a `requirements.txt` file:**
    If you don't have one, you can create it automatically by running this command in your terminal. This will capture all the libraries you've installed.
    ```bash
    pip freeze > requirements.txt
    ```

3.  **Create and activate a virtual environment:**
    ```bash
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate

    # For macOS/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

4.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

---

## ⚙️ Usage

Make sure your local LLM server is running before executing the agents.

### Running the Drafter Agent
Execute the script from your terminal and follow the interactive prompts.
```bash
python Drafter.py
