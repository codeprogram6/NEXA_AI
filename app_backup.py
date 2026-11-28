import os
import streamlit as st
from datetime import datetime

# ---------------------------------
# ENVIRONMENT VARIABLES
# ---------------------------------

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory

# ---------------------------------
# PATHS
# ---------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(BASE_DIR, "data", "pdfs")
FAISS_DIR = os.path.join(BASE_DIR, "data", "faiss_index")

os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="NEXA AI - PDF Assistant",
    page_icon="🤖",
    layout="wide"
)

# ---------------------------------
# LOAD CSS
# ---------------------------------

def load_css():
    css_path = os.path.join(BASE_DIR, "style.css")

    if os.path.exists(css_path):
        with open(css_path, encoding="utf-8") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )

load_css()

# ---------------------------------
# GET API SETTINGS
# ---------------------------------

def get_api_settings():

    api_key = os.getenv("GROQ_API_KEY")

    model_name = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b"
    )

    try:
        if not api_key:
            api_key = st.secrets["GROQ_API_KEY"]

        model_name = st.secrets.get(
            "GROQ_MODEL",
            model_name
        )

    except Exception:
        pass

    return api_key, model_name

# ---------------------------------
# SESSION STATE
# ---------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

if "active_chat" not in st.session_state:
    st.session_state.active_chat = "New Chat"

if "chat_counter" not in st.session_state:
    st.session_state.chat_counter = 0

# ---------------------------------
# EMBEDDINGS
# ---------------------------------

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

# ---------------------------------
# PROCESS PDF FILES
# ---------------------------------

def process_pdfs():

    documents = []

    for filename in os.listdir(PDF_DIR):

        if filename.lower().endswith(".pdf"):

            path = os.path.join(PDF_DIR, filename)

            loader = PyPDFLoader(path)
            docs = loader.load()

            for doc in docs:
                doc.metadata["source"] = filename

            documents.extend(docs)

    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    embeddings = get_embeddings()

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    vectorstore.save_local(FAISS_DIR)

    return vectorstore

# ---------------------------------
# LOAD SAVED DATABASE
# ---------------------------------

def load_saved_database():

    index_file = os.path.join(
        FAISS_DIR,
        "index.faiss"
    )

    if os.path.exists(index_file):

        return FAISS.load_local(
            FAISS_DIR,
            get_embeddings(),
            allow_dangerous_deserialization=True
        )

    return None

if st.session_state.vectorstore is None:

    try:
        st.session_state.vectorstore = load_saved_database()
    except Exception:
        st.session_state.vectorstore = None

# ---------------------------------
# AI MODEL
# ---------------------------------

def get_qa_chain(vectorstore):

    api_key, model_name = get_api_settings()

    if not api_key:
        st.error(
            "GROQ_API_KEY missing. "
            "Please add it in Streamlit Secrets."
        )
        return None

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0.2
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 4}
        ),
        memory=memory,
        return_source_documents=True
    )

    return chain

# ---------------------------------
# CHAT HISTORY FUNCTIONS
# ---------------------------------

def save_current_chat():

    name = st.session_state.active_chat

    if name != "New Chat" and st.session_state.messages:

        st.session_state.chat_history[name] = (
            st.session_state.messages.copy()
        )

def start_new_chat():

    save_current_chat()

    st.session_state.chat_counter += 1

    st.session_state.active_chat = (
        f"Chat {st.session_state.chat_counter}"
    )

    st.session_state.messages = []

# ---------------------------------
# SIDEBAR
# ---------------------------------

with st.sidebar:

    st.markdown(
        '<div class="nexa-logo">✦ NEXA AI</div>',
        unsafe_allow_html=True
    )

    st.caption("Your intelligent PDF assistant")

    st.markdown("---")

    st.subheader("📚 PDF Library")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Process PDF Documents",
        use_container_width=True
    ):

        if uploaded_files:

            for file in uploaded_files:

                file_path = os.path.join(
                    PDF_DIR,
                    file.name
                )

                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())

            with st.spinner("Processing PDF documents..."):

                try:
                    new_vectorstore = process_pdfs()

                    if new_vectorstore:

                        st.session_state.vectorstore = new_vectorstore
                        st.session_state.messages = []

                        st.success(
                            "PDFs processed successfully!"
                        )

                    else:
                        st.warning("No readable PDF content found.")

                except Exception as e:
                    st.error(f"PDF processing error: {e}")

        else:
            st.warning("Please upload PDF documents.")

    st.markdown("---")

    st.subheader("Saved Documents")

    saved_pdfs = [
        f for f in os.listdir(PDF_DIR)
        if f.lower().endswith(".pdf")
    ]

    if saved_pdfs:

        for pdf in saved_pdfs:

            st.write(f"📄 {pdf}")

            if st.button(
                f"Remove {pdf}",
                key=f"remove_{pdf}"
            ):

                os.remove(
                    os.path.join(PDF_DIR, pdf)
                )

                try:
                    st.session_state.vectorstore = process_pdfs()
                except Exception as e:
                    st.error(f"Database update error: {e}")

                st.session_state.messages = []

                st.rerun()

    else:
        st.caption("No documents uploaded yet.")

    st.markdown("---")

    st.subheader("💬 Chat History")

    if st.button(
        "＋ New Chat",
        use_container_width=True
    ):

        start_new_chat()
        st.rerun()

    for chat_name in list(
        st.session_state.chat_history.keys()
    ):

        if st.button(
            f"💬 {chat_name}",
            key=f"history_{chat_name}",
            use_container_width=True
        ):

            save_current_chat()

            st.session_state.active_chat = chat_name

            st.session_state.messages = (
                st.session_state.chat_history[chat_name].copy()
            )

            st.rerun()

    if st.button(
        "Clear Current Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

# ---------------------------------
# MAIN HEADER
# ---------------------------------

st.markdown(
    """
    <div class="nexa-header">
        <h1>AI PDF Assistant</h1>
        <p>Ask questions. Get intelligent answers from your documents.</p>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    f"Current conversation: {st.session_state.active_chat}"
)

# ---------------------------------
# WELCOME SCREEN
# ---------------------------------

if st.session_state.vectorstore is None:

    st.markdown(
        """
        <div class="nexa-welcome">
            <div class="welcome-icon">✦</div>
            <h2>Welcome to NEXA AI</h2>
            <p>Upload your PDF documents from the sidebar
            and start asking questions.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="nexa-card">
                <h3>📄 PDF Reading</h3>
                <p>Understand your documents quickly.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="nexa-card">
                <h3>🧠 Smart Answers</h3>
                <p>Ask questions in natural language.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="nexa-card">
                <h3>⚡ Fast Search</h3>
                <p>Find information from your PDFs.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ---------------------------------
# CHAT INTERFACE
# ---------------------------------

else:

    st.markdown(
        '<div class="status-pill">● Knowledge Base Ready</div>',
        unsafe_allow_html=True
    )

    # DISPLAY PREVIOUS MESSAGES

    for index, message in enumerate(
        st.session_state.messages
    ):

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                st.download_button(
                    label="⬇️ Download Answer",
                    data=message["content"],
                    file_name=f"NEXA_Answer_{index}.txt",
                    mime="text/plain",
                    key=f"download_{st.session_state.active_chat}_{index}"
                )

                sources = message.get("sources", [])

                if sources:

                    with st.expander("📚 View PDF Sources"):

                        for source in sources:

                            st.write(
                                f"📄 {source['name']} — Page {source['page']}"
                            )

    # USER INPUT

    user_question = st.chat_input(
        "Ask anything about your PDF documents..."
    )

    if user_question:

        st.session_state.messages.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("NEXA AI is thinking..."):

                try:

                    qa_chain = get_qa_chain(
                        st.session_state.vectorstore
                    )

                    if qa_chain:

                        result = qa_chain.invoke({
                            "question": user_question
                        })

                        answer = result["answer"]

                        st.markdown(answer)

                        # EXTRACT PDF SOURCES

                        sources = []
                        seen = set()

                        for doc in result.get(
                            "source_documents", []
                        ):

                            source_name = doc.metadata.get(
                                "source", "PDF"
                            )

                            page_number = (
                                doc.metadata.get("page", 0) + 1
                            )

                            key = (source_name, page_number)

                            if key not in seen:

                                sources.append({
                                    "name": source_name,
                                    "page": page_number
                                })

                                seen.add(key)

                        st.download_button(
                            label="⬇️ Download Answer",
                            data=answer,
                            file_name=(
                                "NEXA_Answer_"
                                + datetime.now().strftime(
                                    "%Y%m%d_%H%M%S"
                                )
                                + ".txt"
                            ),
                            mime="text/plain",
                            key="download_latest_answer"
                        )

                        if sources:

                            with st.expander("📚 View PDF Sources"):

                                for source in sources:

                                    st.write(
                                        f"📄 {source['name']} — Page {source['page']}"
                                    )

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })

                        save_current_chat()

                except Exception as e:

                    st.error(f"Error: {e}")