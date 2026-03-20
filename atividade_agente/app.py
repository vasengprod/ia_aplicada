import streamlit as st
import warnings
import numexpr
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import PromptTemplate

# Ignorar avisos irrelevantes no terminal
warnings.filterwarnings("ignore")

# --- 1. CONFIGURAÇÃO DA INTERFACE ---
st.set_page_config(page_title="Agente IA Local")
st.title("🤖 Agente Inteligente Local")
st.markdown("Busca Web, Calculadora e Memória integrados.")

# --- 2. CARREGAMENTO DO MODELO ---
@st.cache_resource
def carregar_modelo():
    pipe = pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        max_new_tokens=150,    
        temperature=0.01,    
        do_sample=True,
        return_full_text=False,
        device_map="auto"      
    )
    return HuggingFacePipeline(pipeline=pipe)

llm = carregar_modelo()

# --- 3. FERRAMENTAS ---
@tool
def calculadora(expressao: str) -> str:
    """Útil para fazer contas matemáticas. Entrada: apenas a expressão (ex: 2+2)."""
    try:
        # Limpeza básica de caracteres que o LLM pode enviar errado
        clean_expr = str(expressao).replace('"', '').replace("'", "").strip()
        return str(numexpr.evaluate(clean_expr))
    except Exception:
        return "Erro no cálculo. Certifique-se de enviar apenas números e sinais."

busca_web = DuckDuckGoSearchRun(name="Busca_Web")
tools = [calculadora, busca_web]

# --- 4. PROMPT (TEMPLATE) - OBRIGATÓRIO CONTER {tools} e {tool_names} ---
template = '''Você é um assistente que ajuda o usuário.
Você tem acesso às seguintes ferramentas:
{tools}

Para usar uma ferramenta, você DEVE seguir exatamente este formato:

Thought: preciso usar uma ferramenta para responder
Action: uma ferramenta de [{tool_names}]
Action Input: o que enviar para a ferramenta
Observation: o resultado da ferramenta
... (este ciclo Thought/Action/Action Input/Observation pode se repetir)
Thought: agora eu sei a resposta final
Final Answer: a resposta final para o usuário

Se você já souber a resposta ou for apenas conversa, responda direto com Final Answer.

Comece!
Question: {input}
Histórico recente: {chat_history}
Thought:{agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)

# --- 5. CRIAÇÃO DO AGENTE ---
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True, 
    handle_parsing_errors=True, 
    max_iterations=3
)

# --- 6. INTERFACE DE CHAT ---
if "mensagens" not in st.session_state:
    st.session_state.mensagens = []

# Exibir mensagens anteriores
for msg in st.session_state.mensagens:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Entrada do usuário
comando = st.chat_input("Pergunte algo ou peça um cálculo...")

if comando:
    # Gerar string de histórico para o agente (Memória)
    historico_recente = st.session_state.mensagens[-2:]
    historico_str = "\n".join([f"{m['role']}: {m['content']}" for m in historico_recente])
    
    st.session_state.mensagens.append({"role": "user", "content": comando})
    with st.chat_message("user"):
        st.markdown(comando)
        
    with st.chat_message("assistant"):
        with st.spinner("O robô está pensando..."):
            try:
                resposta = agent_executor.invoke({
                    "input": comando, 
                    "chat_history": historico_str or "Sem histórico ainda."
                })
                texto_resposta = resposta['output']
            except Exception as e:
                texto_resposta = f"Erro no processamento: {e}"
            
        st.markdown(texto_resposta)
        st.session_state.mensagens.append({"role": "assistant", "content": texto_resposta})