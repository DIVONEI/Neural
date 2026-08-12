#define _WIN32_WINNT 0x0A00
#define NOMINMAX

#include <iostream>
#include <string>
#include <sstream>
#include <thread>
#include <mutex>
#include <atomic>
#include <vector>
#include <map>
#include <set>
#include <fstream>
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstdlib>

#include "../include/RedeNeural.h"
#include "../include/Matriz.h"
#include "../include/Dataset.h"
#include "../include/Trainer.h"
#include "../include/Loss.h"
#include "../third_party/httplib.h"

using namespace neural;

// ==========================================
// Variáveis Globais do Gerador de Texto
// ==========================================
const int CONTEXT_SIZE = 15;
const std::string ARQUIVO_TEXTO = "texto.txt";
const std::string ARQUIVO_MODELO = "livro_ia.ncpp";

RedeNeural rede_global;
std::map<unsigned char, int> char_to_idx;
std::map<int, unsigned char> idx_to_char;
int vocab_size = 0;

std::atomic<bool> treinando_ativo{false};
std::string status_treino = "Aguardando comando.";
std::mutex mtx_status;

// Função para ler o arquivo de texto
std::string ler_arquivo(const std::string& caminho) {
    std::ifstream arquivo(caminho);
    if (!arquivo.is_open()) throw std::runtime_error("Nao foi possivel abrir o arquivo de texto.");
    std::stringstream buffer;
    buffer << arquivo.rdbuf();
    return buffer.str();
}

// Função para construir o vocabulário (Agora lendo em Bytes)
void construir_vocabulario(const std::string& texto) {
    std::set<unsigned char> chars_unicos;

    // Pega cada byte do texto
    for (char c : texto) {
        chars_unicos.insert(static_cast<unsigned char>(c));
    }

    std::vector<unsigned char> vocabulario(chars_unicos.begin(), chars_unicos.end());
    vocab_size = vocabulario.size();

    char_to_idx.clear();
    idx_to_char.clear();
    for (int i = 0; i < vocab_size; ++i) {
        char_to_idx[vocabulario[i]] = i;
        idx_to_char[i] = vocabulario[i];
    }
}

// ==========================================
// Thread de Treinamento em Background
// ==========================================
void treinar_em_background() {
    {
        std::lock_guard<std::mutex> lock(mtx_status);
        status_treino = "Carregando texto...";
    }

    std::string texto;
    try {
        texto = ler_arquivo(ARQUIVO_TEXTO);
        construir_vocabulario(texto);
    } catch (...) {
        std::lock_guard<std::mutex> lock(mtx_status);
        status_treino = "Erro ao carregar texto.txt";
        treinando_ativo = false;
        return;
    }

    Dataset dataset;
    for (size_t i = 0; i + CONTEXT_SIZE < texto.size(); ++i) {
        Matriz entrada(1, CONTEXT_SIZE * vocab_size);
        Matriz saida(1, vocab_size);

        for (int j = 0; j < CONTEXT_SIZE; ++j) {
            unsigned char c = static_cast<unsigned char>(texto[i + j]); // MUDADO AQUI
            if (char_to_idx.count(c)) {
                entrada(0, j * vocab_size + char_to_idx[c]) = 1.0;
            }
        }
        unsigned char c_alvo = static_cast<unsigned char>(texto[i + CONTEXT_SIZE]); // MUDADO AQUI
        if (char_to_idx.count(c_alvo)) {
            saida(0, char_to_idx[c_alvo]) = 1.0;
        }
        //----------------------------------------------------------------
        saida(0, char_to_idx[texto[i + CONTEXT_SIZE]]) = 1.0;
        dataset.adicionar(entrada, saida);
    }

    RedeNeural rede_nova;
    std::ifstream check_file(ARQUIVO_MODELO);
    if (check_file.good()) {
        rede_nova.carregar(ARQUIVO_MODELO);
        status_treino = "Modelo existente carregado. Continuando treino...";
    } else {
        std::size_t tam_entrada = static_cast<std::size_t>(CONTEXT_SIZE) * static_cast<std::size_t>(vocab_size);
        rede_nova.adicionar(Camada(tam_entrada, 128, TipoAtivacao::TANH, 0.001, 0.1));
        rede_nova.adicionar(Camada(128, static_cast<std::size_t>(vocab_size), TipoAtivacao::SOFTMAX, 0.0, 0.0));
        status_treino = "Nova rede criada. Iniciando treino...";
    }

    Trainer trainer;
    // Treina em blocos de 200 épocas e salva
    for (int bloco = 0; bloco < 5; ++bloco) { // 5 blocos de 200 = 1000 epocas
        if (!treinando_ativo) break;
        trainer.treinar(rede_nova, dataset, 200, 0.01, false, 64); // false para não poluir o console

        {
            std::lock_guard<std::mutex> lock(mtx_status);
            std::ostringstream oss;
            oss << "Treinando... Bloco " << bloco + 1 << "/5 (200 epocas cada)";
            status_treino = oss.str();
        }
        rede_nova.salvar(ARQUIVO_MODELO); // Salva o checkpoint
    }

    rede_global = rede_nova;

    {
        std::lock_guard<std::mutex> lock(mtx_status);
        status_treino = "Treino concluido e modelo salvo!";
    }
    treinando_ativo = false;
}

// ==========================================
// Função Principal
// ==========================================
int main() {
    std::cout << "========================================\n";
    std::cout << " SERVIDOR DA IA - GERADOR DE TEXTO\n";
    std::cout << "========================================\n";

    // Tenta carregar modelo e vocabulário existente ao iniciar
    try {
        std::string texto = ler_arquivo(ARQUIVO_TEXTO);
        construir_vocabulario(texto);
        rede_global.carregar(ARQUIVO_MODELO);
        status_treino = "Modelo carregado e pronto para gerar texto!";
        std::cout << "[OK] Modelo de IA carregado com sucesso!\n";
    } catch (...) {
        status_treino = "Nenhum modelo encontrado. Clique em Treinar.";
        std::cout << "[AVISO] Nenhum modelo encontrado. necessario treinar.\n";
    }

    httplib::Server server;

    // Serve os arquivos da pasta "web"
    server.set_mount_point("/", "./web");

    // Rota para iniciar o treino
    server.Get("/treinar", [](const httplib::Request&, httplib::Response& res) {
        if (!treinando_ativo) {
            treinando_ativo = true;
            std::thread(treinar_em_background).detach();
            res.set_content("Treino iniciado", "text/plain");
        } else {
            res.set_content("Ja esta treinando", "text/plain");
        }
    });

    // Rota para checar status
    server.Get("/status", [](const httplib::Request&, httplib::Response& res) {
        std::lock_guard<std::mutex> lock(mtx_status);
        res.set_content(status_treino, "text/plain; charset=utf-8");
    });

    // Rota para gerar texto
    server.Get("/gerar", [](const httplib::Request& req, httplib::Response& res) {
        if (vocab_size == 0) {
            res.set_content("Erro: Vocabulario nao carregado.", "text/plain");
            return;
        }

        // Pega parâmetros da URL (ex: /gerar?seed=o rato&temp=0.8&tam=200)
        std::string seed = req.has_param("seed") ? req.get_param_value("seed") : "";
        double temp = req.has_param("temp") ? std::stod(req.get_param_value("temp")) : 0.8;
        int tam = req.has_param("tam") ? std::stoi(req.get_param_value("tam")) : 200;

        if (seed.size() < (size_t)CONTEXT_SIZE) {
            // Se a seed for menor que o contexto, preenche com espaços
            seed = std::string(CONTEXT_SIZE - seed.size(), ' ') + seed;
        }

        std::string texto_gerado = seed;
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
//-----------------------------------------------------------------------------------------------------
        for (int i = 0; i < tam; ++i) {
            std::string contexto_str = texto_gerado.substr(texto_gerado.size() - CONTEXT_SIZE, CONTEXT_SIZE);

            Matriz entrada(1, CONTEXT_SIZE * vocab_size);
            for (int j = 0; j < CONTEXT_SIZE; ++j) {
                unsigned char c = static_cast<unsigned char>(contexto_str[j]); // Corrigido para unsigned char
                if (char_to_idx.count(c)) {
                    entrada(0, j * vocab_size + char_to_idx[c]) = 1.0;
                }
            }

            Matriz previsao = rede_global.forward(entrada, false);

            // Aplicar Temperatura
            std::vector<double> probs(vocab_size);
            double soma = 0.0;
            for (int j = 0; j < vocab_size; ++j) {
                double p = std::log(std::max(previsao(0, j), 1e-12)) / temp;
                probs[j] = std::exp(p);
                soma += probs[j];
            }
            for (int j = 0; j < vocab_size; ++j) probs[j] /= soma;

            // Sorteio baseado nas probabilidades
            double r = dis(gen);
            double soma_prob = 0.0;
            int idx_previsto = vocab_size - 1; // AQUI ELE É DECLARADO!

            for (int j = 0; j < vocab_size; ++j) {
                soma_prob += probs[j];
                if (r <= soma_prob) {
                    idx_previsto = j;
                    break;
                }
            }

            // Adiciona o byte gerado à string final
            texto_gerado += static_cast<char>(idx_to_char[idx_previsto]); // MUDADO AQUI
        }
        // Devolve apenas o texto gerado (sem a seed)
        res.set_content(texto_gerado.substr(CONTEXT_SIZE), "text/plain; charset=utf-8");
    });
    // Rota para receber upload de PDF (Raw Body)
    server.Post("/upload_pdf", [](const httplib::Request& req, httplib::Response& res) {
        if (treinando_ativo) {
            res.set_content("Erro: Ja existe um treino em andamento. Aguarde.", "text/plain; charset=utf-8");
            return;
        }

        if (req.body.empty()) {
            res.set_content("Erro: Nenhum dado de arquivo recebido.", "text/plain; charset=utf-8");
            return;
        }

        // 1. Salva o corpo da requisição (o PDF binário) direto no arquivo temporário
        std::ofstream out_pdf("temp_upload.pdf", std::ios::binary);
        out_pdf.write(req.body.data(), req.body.size());
        out_pdf.close();

        // 2. Chamar o pdftotext.exe para extrair o texto
        //std::string comando = "pdftotext.exe temp_upload.pdf " + ARQUIVO_TEXTO;
        std::string comando = "pdftotext.exe -enc UTF-8 temp_upload.pdf " + ARQUIVO_TEXTO;
        int result = std::system(comando.c_str());

        // 3. Remover o PDF temporário
        std::remove("temp_upload.pdf");

        if (result != 0) {
            res.set_content("Erro: Falha ao executar pdftotext.exe. Ele esta na mesma pasta do executavel?", "text/plain; charset=utf-8");
            return;
        }

        // Verifica se o texto.txt não ficou vazio
        std::ifstream check_txt(ARQUIVO_TEXTO);
        if (!check_txt.good() || check_txt.peek() == std::ifstream::traits_type::eof()) {
            res.set_content("Erro: O PDF nao gerou texto (pode ser um PDF de imagens).", "text/plain; charset=utf-8");
            return;
        }
        check_txt.close();

        // Deleta o modelo antigo porque o vocabulário do novo livro pode ser diferente
        std::remove(ARQUIVO_MODELO.c_str());

        // 4. Iniciar o treino em background com o novo texto.txt
        treinando_ativo = true;
        std::thread(treinar_em_background).detach();

        res.set_content("PDF recebido e texto extraido! Iniciando treino...", "text/plain; charset=utf-8");
    });

    std::cout << "\nServidor rodando! Abra seu navegador e acesse:\n";
    std::cout << ">>> http://localhost:8080 <<<\n";
    server.listen("0.0.0.0", 8080);

    return 0;
}
