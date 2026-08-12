🧠 NeuralCPP - Framework de Deep Learning do Zero

Um framework de Rede Neural Artificial escrito em C++ puro, sem o uso de bibliotecas externas de Machine Learning (como PyTorch ou TensorFlow). O projeto implementa toda a matemática fundamental do zero, desde a multiplicação de matrizes até o algoritmo de Backpropagation.

Além da engine de IA, o projeto inclui um servidor web embutido (usando cpp-httplib) que fornece uma interface gráfica completa para treinar modelos, fazer upload de PDFs e gerar texto no estilo ChatGPT.
✨ Funcionalidades

    Engine Matemática Própria: Classe Matriz com move semantics, operadores sobrecarregados e otimização de cache.
    Backpropagation Completo: Implementação da Regra da Cadeia do cálculo multivariável.
    Otimizadores: Gradient Descent, Momentum e Adam Optimizer (com correção de viés).
    Regularização: L2 (Weight Decay) e Inverted Dropout para evitar overfitting.
    Data Science Pipeline: Leitura de CSV, Train/Test Split, Mini-Batch Training e StandardScaler (Normalização automática).
    Classificação Multiclasse: Função Softmax na saída e função de perda Cross-Entropy.
    Geração de Texto (Char-RNN): Rede neural capaz de ler um livro, aprender o estilo do autor e gerar texto autoregressivo com controle de Temperatura (Criatividade).
    Interface Web Full-Stack: Backend C++ multithread + Frontend HTML/CSS/JS separado.
    Leitor de PDF: Upload de livros em PDF direto pela interface web, usando o pdftotext para extração de texto cru em UTF-8.

🛠️ Arquitetura do Código

O framework foi desacoplado em componentes independentes:

    Matriz: Estrutura de dados 1D para representação de matrizes e operações matemáticas.
    Camada: Encapsula pesos, bias, funções de ativação (Sigmoid, Tanh, ReLU, Softmax) e cálculo de gradientes.
    RedeNeural: Orquestra as camadas, gerencia o ciclo de Forward/Backward e persiste os pesos no disco (Binário customizado).
    Trainer: Gerencia o loop de épocas, Mini-Batches, cálculo de Acurácia e atualização via Adam.
    Dataset: Carga de arquivos CSV, divisão Treino/Teste e normalização StandardScaler.

🚀 Como Compilar e Rodar
Pré-requisitos

    Compilador C++ com suporte a C++11 ou superior (ex: MinGW GCC).
    IDE como Code::Blocks ou VS Code.
    Biblioteca cpp-httplib (incluída na pasta third_party).
    Utilitário pdftotext.exe (incluído na raiz do projeto) para a função de leitura de PDF.

Configuração do Compilador

    Ative as otimizações de velocidade (-O2 ou -O3).
    Linker flags necessárias: -lws2_32 (Para o servidor web funcionar no Windows).

Executando

    Compile o projeto.
    Execute o arquivo gerado.
    Abra seu navegador em: http://localhost:8080

📖 Como Usar

    Classificação: Use a aba de Diabetes para treinar a IA com dados médicos e prever a chance de um paciente ter a doença.
    Geração de Texto: 
        Faça upload de um livro em PDF pela interface web.
        Clique em "Treinar IA" (o C++ vai extrair o texto e treinar em background).
        Digite as primeiras palavras de uma história.
        Ajuste o slider de "Temperatura" (mais baixo = mais lógico, mais alto = mais criativo) e clique em "Gerar Texto".

🧰 Tecnologias Utilizadas

    Linguagem: C++ (Modern C++)
    Rede: cpp-httplib (Servidor HTTP)
    Frontend: HTML5, CSS3, JavaScript (Fetch API)
    Matemática: Cálculo (Regra da Cadeia), Álgebra Linear, Estatística (Desvio Padrão).

Desenvolvido do zero como estudo aprofundado de Inteligência Artificial e engenharia de software em C++.

