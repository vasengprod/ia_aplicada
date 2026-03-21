# 🤖 Agente Inteligente Local com Raciocínio ReAct

Este projeto consiste em um Agente de Inteligência Artificial capaz de realizar tarefas de forma autônoma, utilizando um modelo de linguagem local (LLM) integrado a ferramentas externas de busca e cálculo.

A atividade faz parte da disciplina de IA Aplicada.

## 🚀 Funcionalidades

O agente utiliza o framework **LangChain** para implementar a lógica **ReAct** (Reason + Act), permitindo que ele "pense" antes de agir.

- **Cérebro (LLM):** Qwen-2.5-0.5B-Instruct (Modelo leve que roda localmente).
- **Ferramenta de Cálculo:** Integração com a biblioteca `numexpr` para precisão em operações matemáticas.
- **Ferramenta de Busca:** Acesso em tempo real à internet através do `DuckDuckGo Search`.
- **Interface de Usuário:** Desenvolvida em **Streamlit** para uma experiência de chat moderna e visual.
- **Memória de Curto Prazo:** O agente mantém o contexto das últimas mensagens da conversa.


## 🛠️ Como o Agente funciona?

O agente segue um fluxo de raciocínio estruturado:
1. **Thought (Pensamento):** Analisa a intenção do usuário.
2. **Action (Ação):** Decide qual ferramenta utilizar (Calculadora ou Busca).
3. **Action Input (Entrada):** Prepara os dados para a ferramenta.
4. **Observation (Observação):** Lê o resultado retornado pela ferramenta.
5. **Final Answer (Resposta):** Formula a resposta final baseada no raciocínio completo.

## 🚀 Melhorias Futuras e Evolução

Para versões futuras deste agente, as seguintes melhorias podem ser implementadas para aumentar a robustez e a utilidade do sistema:

1. **Troca para Modelos Maiores (Quantizados):** Utilizar modelos com mais parâmetros (ex: Llama-3 8B ou Mistral 7B) através de técnicas de quantização (4-bit), permitindo um raciocínio lógico mais complexo sem exigir hardware de alto custo.
2. **Refinamento de Prompt (Few-Shot):** Adicionar exemplos de interações no sistema de prompt para diminuir erros de formatação e alucinações em tarefas complexas.
3. **Memória Persistente:** Substituir a memória de sessão do Streamlit por um banco de dados (SQLite ou Redis), permitindo que o agente lembre de conversas passadas mesmo após o reinício do servidor.
4. **Suporte a Multimodalidade:** Integrar ferramentas de visão computacional para que o agente possa analisar imagens enviadas pelo usuário no chat.