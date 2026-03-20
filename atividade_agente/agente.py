import warnings
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
import numexpr

warnings.filterwarnings("ignore")

print("Carregando o modelo de IA... (Ajustando os parafusos!)")

# 1. Configurando o Modelo Local (Agora com return_full_text=False)
pipe = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    max_new_tokens=150,    
    temperature=0.01,    
    do_sample=True,
    return_full_text=False, # <-- A CORREÇÃO MÁGICA PARA O TEXTO REPETIDO
    device_map="auto"      
)

llm = HuggingFacePipeline(pipeline=pipe)

# 2. Configurando a Ferramenta
@tool
def calculadora(expressao: str) -> str:
    """Ferramenta exclusiva para contas de matemática. Entrada deve ser só a equação (ex: 2 + 2)."""
    try:
        resultado = numexpr.evaluate(expressao)
        return str(resultado)
    except Exception:
        return "Expressão inválida."

tools = [calculadora]

# 3. Prompt blindado contra alucinações
template = '''Você é um assistente inteligente.
Ferramentas disponíveis:
{tools}

Se a pergunta for uma CONTA MATEMÁTICA, use este formato exato:
Question: a pergunta original
Thought: preciso calcular
Action: {tool_names}
Action Input: a expressão matemática (ex: 5 * 5)
Observation: o resultado da ferramenta
Thought: tenho o resultado
Final Answer: a resposta final da conta

Se a pergunta for de TEXTO, conhecimentos gerais, ou se você NÃO SOUBER a resposta, NÃO use ferramentas. Use este formato direto:
Question: a pergunta original
Thought: posso responder direto sem ferramentas.
Final Answer: [Sua resposta aqui. Se não souber o assunto, diga "Sou um modelo leve e não tenho essa informação."]

Comece!

Question: {input}
Thought:{agent_scratchpad}'''

prompt = PromptTemplate.from_template(template)

agent = create_react_agent(llm, tools, prompt)

# max_iterations=3 corta o loop infinito pela raiz
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True, 
    handle_parsing_errors=True,
    max_iterations=3 
)

# 4. Interface simples
print("\n" + "="*40)
print("🤖 Agente Inteligente Pronto!")
print("Faça perguntas gerais ou peça para calcular algo.")
print("Digite 'sair' para encerrar.")
print("="*40 + "\n")

while True:
    comando = input("Você: ")
    
    if comando.lower() == 'sair':
        print("Encerrando o agente. Até mais!")
        break
        
    try:
        resposta = agent_executor.invoke({"input": comando})
        print(f"\n🤖 Resposta Final: {resposta['output']}\n")
    except Exception as e:
        print(f"\n⚠️ Ocorreu um erro: {e}\n")