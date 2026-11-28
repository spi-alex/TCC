"""
extrair_e_comparar.py

1. Extrai os hashes (aHash, pHash, dHash) de todas as imagens originais
   e degradadas.
2. Calcula a Distância de Hamming normalizada entre cada imagem original
   e cada uma de suas versões degradadas (pares positivos de degradação,
   seção 7.3 do TCC).
3. Calcula a distância entre veículos DIFERENTES (pares negativos) e
   classifica cada par por dificuldade, lendo a ficha de documentação
   do banco — ver a seção CLASSIFICAÇÃO DOS PARES NEGATIVOS abaixo.
4. Também mede o tempo de extração de cada hash, para a análise de custo
   computacional (seção 7.6).
5. Salva tudo em outputs/distancias.csv, pronto para o analisar.py.

-------------------------------------------------------------------------
CLASSIFICAÇÃO DOS PARES NEGATIVOS (seção 7.3 e Quadro 5 do TCC)
-------------------------------------------------------------------------
Nem todo par negativo tem o mesmo peso. Comparar um Fiat branco com uma
carreta preta é fácil: qualquer algoritmo separa os dois. Comparar dois
Corolla prata do mesmo ano é o caso que decide o limiar, e é o caso que
aparece de verdade quando se procura um veículo em um acervo.

O Quadro 5 do TCC nomeia isso como ameaça à validade: "limiar otimista
por ausência de pares negativos difíceis". Um banco só com pares fáceis
produz uma AUC alta e um limiar generoso que desmorona em operação.

Por isso cada par negativo sai rotulado na coluna subtipo_negativo:

    dificil_modelo_e_cor  mesmo modelo E mesma cor  (o caso mais exigente)
    dificil_modelo        mesmo modelo, cor diferente
    facil                 modelos diferentes
    nao_classificado      sem ficha de documentação para decidir

A classificação vem de data/documentacao_banco_imagens.csv, colunas
modelo_aproximado e cor_predominante. Sem esse arquivo o script continua
rodando normalmente, e todo par sai como "nao_classificado" — o
comportamento anterior à existência desta coluna.

ATENÇÃO: a coluna cor_predominante, quando preenchida automaticamente
pelo baixar_dataset.py, é ESTIMADA. Um erro de cor rebaixa um par de
"dificil_modelo_e_cor" para "dificil_modelo" ou vice-versa. Confira a
ficha a olho antes de reportar o limiar final no TCC.

USO:
    python3 extrair_e_comparar.py \
        --originais ../data/originals \
        --degradadas ../data/degraded \
        --documentacao ../data/documentacao_banco_imagens.csv \
        --saida ../outputs/distancias.csv

Formato do CSV de saída (uma linha por comparação x algoritmo):
    veiculo, tipo_par, subtipo_negativo, eixo, fator, nivel, algoritmo,
    distancia_normalizada, tempo_extracao_ms
"""

import argparse
import csv
import os
import time

from hashes import ALGORITMOS
from distancia import hamming_normalizada


def cronometrar_hash(funcao_hash, caminho_imagem):
    """Executa a extração do hash medindo o tempo em milissegundos."""
    t0 = time.perf_counter()
    h = funcao_hash(caminho_imagem)
    t1 = time.perf_counter()
    return h, (t1 - t0) * 1000.0


def carregar_documentacao(caminho_csv):
    """
    Lê a ficha do banco de imagens e devolve {veiculo: (modelo, cor)}.

    Devolve dicionário vazio se o arquivo não existir ou não tiver as
    colunas necessárias. Isso é intencional: a ficha é um refinamento da
    análise, não um pré-requisito para rodar a pipeline. Quem estiver
    testando com dados sintéticos não deve ser bloqueado por ela.
    """
    if not caminho_csv or not os.path.exists(caminho_csv):
        return {}

    documentacao = {}
    with open(caminho_csv, newline="", encoding="utf-8") as arquivo:
        leitor = csv.DictReader(arquivo)
        if not leitor.fieldnames:
            return {}
        if "modelo_aproximado" not in leitor.fieldnames:
            return {}

        for linha in leitor:
            identificador = (linha.get("identificador_veiculo") or "").strip()
            if not identificador:
                continue
            modelo = (linha.get("modelo_aproximado") or "").strip().lower()
            cor = (linha.get("cor_predominante") or "").strip().lower()
            documentacao[identificador] = (modelo, cor)

    return documentacao


# Valores que significam "não sei", e que portanto não podem ser tratados
# como igualdade. Sem esta checagem, dois veículos sem modelo informado
# apareceriam como "mesmo modelo" e virariam pares difíceis falsos —
# exatamente o tipo de erro silencioso que estraga um limiar.
VAZIOS = {"", "nao_informado", "não_informado", "n/a", "na", "-"}


def classificar_par_negativo(veiculo_a, veiculo_b, documentacao):
    """
    Decide a dificuldade de um par negativo a partir da ficha.

    A identidade do veículo é extraída do identificador do ARQUIVO. Se o
    banco tiver duas fotos do mesmo carro (carro01_a, carro01_b), a ficha
    precisa listar as duas com o mesmo identificador_veiculo, senão o par
    positivo de captura seria contado aqui como negativo.
    """
    if not documentacao:
        return "nao_classificado"

    dados_a = documentacao.get(veiculo_a)
    dados_b = documentacao.get(veiculo_b)
    if dados_a is None or dados_b is None:
        return "nao_classificado"

    modelo_a, cor_a = dados_a
    modelo_b, cor_b = dados_b

    if modelo_a in VAZIOS or modelo_b in VAZIOS:
        return "nao_classificado"

    if modelo_a != modelo_b:
        return "facil"

    if cor_a in VAZIOS or cor_b in VAZIOS:
        return "dificil_modelo"

    return "dificil_modelo_e_cor" if cor_a == cor_b else "dificil_modelo"


def parse_nome_degradado(nome_arquivo):
    """
    Extrai veiculo, eixo, fator e nivel do nome do arquivo degradado,
    seguindo a convenção definida em degradar.py:
        <veiculo>__<eixo>_<fator>_<nivel>.jpg
    """
    base = os.path.splitext(nome_arquivo)[0]
    veiculo, resto = base.split("__", 1)
    partes = resto.rsplit("_", 1)
    eixo_fator, nivel = partes[0], partes[1]
    eixo = eixo_fator.split("_", 1)[0]
    fator = eixo_fator
    return veiculo, eixo, fator, nivel


def main():
    parser = argparse.ArgumentParser(description="Extrai hashes e calcula distâncias.")
    parser.add_argument("--originais", default="../data/originals")
    parser.add_argument("--degradadas", default="../data/degraded")
    parser.add_argument("--saida", default="../outputs/distancias.csv")
    parser.add_argument("--documentacao", default="../data/documentacao_banco_imagens.csv",
                        help="ficha do banco, usada para classificar a dificuldade dos "
                             "pares negativos. Opcional (padrão: %(default)s)")
    args = parser.parse_args()

    extensoes = (".jpg", ".jpeg", ".png", ".bmp")

    documentacao = carregar_documentacao(args.documentacao)
    if documentacao:
        print(f"Ficha de documentação lida: {len(documentacao)} veículos descritos.")
    else:
        print(
            f"[aviso] sem ficha utilizável em {args.documentacao}.\n"
            "        Os pares negativos sairão como 'nao_classificado' e não será\n"
            "        possível separar pares difíceis de fáceis na análise."
        )

    # --- Hashes das imagens originais ---
    originais = {}
    for nome in sorted(os.listdir(args.originais)):
        if not nome.lower().endswith(extensoes):
            continue
        veiculo = os.path.splitext(nome)[0]
        caminho = os.path.join(args.originais, nome)
        originais[veiculo] = {}
        for alg_nome, alg_func in ALGORITMOS.items():
            h, tempo_ms = cronometrar_hash(alg_func, caminho)
            originais[veiculo][alg_nome] = (h, tempo_ms)

    if not originais:
        print(f"Nenhuma imagem original encontrada em {args.originais}.")
        return

    print(f"{len(originais)} imagens originais processadas.")

    # --- Hashes das imagens degradadas + cálculo de distância ---
    linhas = []
    arquivos_degradados = [
        f for f in sorted(os.listdir(args.degradadas)) if f.lower().endswith(extensoes)
    ]

    if not arquivos_degradados:
        print(f"Nenhuma imagem degradada encontrada em {args.degradadas}.")
        print("Rode degradar.py antes deste script.")
        return

    for nome in arquivos_degradados:
        veiculo, eixo, fator, nivel = parse_nome_degradado(nome)
        if veiculo not in originais:
            print(f"[aviso] '{veiculo}' não tem imagem original correspondente, pulando {nome}.")
            continue

        caminho = os.path.join(args.degradadas, nome)
        for alg_nome, alg_func in ALGORITMOS.items():
            h_degradado, tempo_ms = cronometrar_hash(alg_func, caminho)
            h_original, _ = originais[veiculo][alg_nome]
            dist = hamming_normalizada(h_original, h_degradado)

            linhas.append({
                "veiculo": veiculo,
                "tipo_par": "positivo_degradacao",
                "subtipo_negativo": "",
                "eixo": eixo,
                "fator": fator,
                "nivel": nivel,
                "algoritmo": alg_nome,
                "distancia_normalizada": round(dist, 4),
                "tempo_extracao_ms": round(tempo_ms, 4),
            })

    # --- Pares negativos: todo par de veículos DIFERENTES, hash original x original ---
    # A classificação por dificuldade acontece uma vez por par, fora do
    # laço de algoritmos: ela depende só dos dois veículos, não do hash.
    veiculos = list(originais.keys())
    for i in range(len(veiculos)):
        for j in range(i + 1, len(veiculos)):
            v1, v2 = veiculos[i], veiculos[j]
            subtipo = classificar_par_negativo(v1, v2, documentacao)

            for alg_nome in ALGORITMOS:
                h1, _ = originais[v1][alg_nome]
                h2, _ = originais[v2][alg_nome]
                dist = hamming_normalizada(h1, h2)
                linhas.append({
                    "veiculo": f"{v1}_vs_{v2}",
                    "tipo_par": "negativo",
                    "subtipo_negativo": subtipo,
                    "eixo": "N/A",
                    "fator": "N/A",
                    "nivel": "N/A",
                    "algoritmo": alg_nome,
                    "distancia_normalizada": round(dist, 4),
                    "tempo_extracao_ms": "",
                })

    os.makedirs(os.path.dirname(args.saida), exist_ok=True)
    with open(args.saida, "w", newline="", encoding="utf-8") as f:
        campos = ["veiculo", "tipo_par", "subtipo_negativo", "eixo", "fator", "nivel",
                  "algoritmo", "distancia_normalizada", "tempo_extracao_ms"]
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)

    n_pos = sum(1 for l in linhas if l["tipo_par"] == "positivo_degradacao")
    negativos = [l for l in linhas if l["tipo_par"] == "negativo"]
    print(f"\n{len(linhas)} linhas salvas em {args.saida}")
    print(f"  - {n_pos} comparações de pares positivos (imagem x degradação)")
    print(f"  - {len(negativos)} comparações de pares negativos (veículo x veículo)")

    # Contagem por dificuldade. Dividida pelo número de algoritmos para
    # informar PARES, e não linhas: cada par gera uma linha por algoritmo,
    # e o número que interessa ao texto do TCC é o de pares.
    n_algoritmos = max(1, len(ALGORITMOS))
    from collections import Counter
    por_subtipo = Counter(l["subtipo_negativo"] for l in negativos)

    print("\n  Pares negativos por dificuldade:")
    for subtipo in ("dificil_modelo_e_cor", "dificil_modelo", "facil", "nao_classificado"):
        quantidade = por_subtipo.get(subtipo, 0) // n_algoritmos
        if quantidade:
            print(f"    {subtipo:22s} {quantidade:6d}")

    dificeis = (
        por_subtipo.get("dificil_modelo_e_cor", 0) + por_subtipo.get("dificil_modelo", 0)
    ) // n_algoritmos

    if dificeis == 0:
        print(
            "\n[ATENÇÃO] Nenhum par negativo difícil neste banco.\n"
            "  Todo par compara veículos de modelos diferentes, então o limiar que\n"
            "  você obtiver será OTIMISTA — é literalmente a ameaça à validade\n"
            "  prevista no Quadro 5 do TCC. Inclua veículos de mesmo modelo e cor\n"
            "  no banco antes de reportar qualquer limiar como resultado."
        )

    print("\nATENÇÃO: os pares negativos aqui são só entre as imagens ORIGINAIS.")
    print("Pares positivos de CAPTURA (2 fotos do mesmo veículo) exigem que você")
    print("tenha mais de uma imagem por veículo, nomeadas ex.: carro01_a.jpg, carro01_b.jpg,")
    print("e um script à parte para compará-las (extensão simples deste, se precisar).")


if __name__ == "__main__":
    main()
