import sys
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import streamlit as st
import os
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 1. CONFIGURACIÓN DE RUTAS ---
DB_DIR = "/data/chroma_db_fv" # Personalizado para Marcos
PDF_VAULT = "/data/fv_pdf_storage" # Personalizado para Marcos

for folder in [DB_DIR, PDF_VAULT]:
    os.makedirs(folder, exist_ok=True)

# --- 2. INICIALIZAR EMBEDDINGS ---
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = get_embeddings()

# --- 3. UI CONFIG ---
st.set_page_config(page_title="F. Broissin Fishing Vessels RAG", page_icon="🧠", layout="wide") 
st.title("Marcos Fishing Vessels RAG (FV RAG - Tailored Edition) under MIT Licence 2026") 

# --- 4. GESTIÓN DE ESTADO (HISTORIAL) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 5. FUNCIONES DE APOYO ---
def get_indexed_files(vector_db):
    """Extrae la lista única de archivos almacenados en la base de datos."""
    try:
        data = vector_db.get()
        if data and 'metadatas' in data:
            filenames = sorted(list(set([m['source'].split('/')[-1] for m in data['metadatas'] if 'source' in m])))
            return filenames
        return []
    except Exception as e:
        print(f"Error al listar archivos: {e}")
        return []

def plot_3d_space(vector_db):
    try:
        data = vector_db.get(include=['embeddings', 'metadatas', 'documents'])
        
        if data['embeddings'] is None or len(data['embeddings']) < 3:
            return None
        
        pca = PCA(n_components=3)
        vis_dims = pca.fit_transform(data['embeddings'])
        df = pd.DataFrame(vis_dims, columns=['x', 'y', 'z'])
        
        df['source'] = [m.get('source', 'unknown').split('/')[-1] for m in data['metadatas']]
        df['preview'] = [d[:100] + "..." for d in data['documents']]
        
        fig = px.scatter_3d(
            df, x='x', y='y', z='z', color='source',
            hover_data=['preview'], height=500,
            template="plotly_dark" 
        )
        fig.update_layout(
            margin=dict(l=0, r=0, b=0, t=0),
            scene=dict(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
            showlegend=True
        )
        return fig
    except Exception as e:
        st.error(f"Error en visualización: {e}")
        return None

# --- 6. SIDEBAR (GESTIÓN Y LISTADO) ---
with st.sidebar:
    st.image("marcospict01.jpeg", use_container_width=True) 
    
    st.header("📂 Knowledge Management")
    uploaded_file = st.file_uploader("🐬 Loading FV-related document (.pdf, .txt) 🚢 ", type=["pdf", "txt"])
    
    if uploaded_file:
        file_path = os.path.join(PDF_VAULT, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.button("🔄 Process and Learn"):
            with st.spinner("Integrating Knowledge..."):
                if uploaded_file.name.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                    data = loader.load()
                elif uploaded_file.name.endswith(".txt"):
                    from langchain_community.document_loaders import TextLoader
                    loader = TextLoader(file_path, encoding='utf-8')
                    data = loader.load()
                
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=300)
                chunks = text_splitter.split_documents(data)
                Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)
                st.success("Knowledge Integrated in my Cyberbrain!")
                st.rerun()

    st.divider()
    st.header("📚 Library Content")
    if os.path.exists(DB_DIR):
        temp_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        files = get_indexed_files(temp_db)
        if files:
            for f in files:
                st.caption(f"✅ {f}")
        else:
            st.info("Library is empty.")

# --- 7. INTERFAZ PRINCIPAL (CHAT Y VISUALIZACIÓN) ---
col_chat, col_viz = st.columns([1.5, 1]) 

if os.path.exists(DB_DIR):
    main_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
else:
    main_db = None

# TODO el chat metido dentro de su bloque correspondiente
with col_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                st.code(msg["content"], language=None) 

    if user_query := st.chat_input("🛟 Master Marcos, please, place your consultation on here in English:...🐧"):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        if main_db:
            retriever = main_db.as_retriever(search_kwargs={"k": 12})
            docs = retriever.get_relevant_documents(user_query)
            context_text = "\n\n".join([doc.page_content for doc in docs])

            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash", 
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                temperature=0.1,
                streaming=True,
                version="v1",
                convert_system_message_to_human=True
            )

            system_instruction = "You are a professional Fishing Vessels expert. ALWAYS respond in English. " 
            prompt = f"{system_instruction}\n\nContext:\n{context_text}\n\nQuestion:\n{user_query}\n\nDetailed Answer in English:"

            with st.chat_message("assistant"):
                placeholder = st.empty()
                full_response = ""
                for chunk in llm.stream(prompt):
                    full_response += chunk.content
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
        else:
            st.warning("Please upload a PDF or TXT document first.")

# Bloque de la visualización galáctica
with col_viz:
    st.subheader("🌐 384D Vectorization in a 3D Vector Space")
    if main_db:
        with st.spinner("Projecting knowledge galaxy...This is my brain inside..."):
            fig = plot_3d_space(main_db)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough vectors to project yet (need at least 3 chunks).")
