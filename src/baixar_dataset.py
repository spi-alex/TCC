"""
baixar_dataset.py

Monta o banco de imagens do TCC a partir de um REPOSITÓRIO PÚBLICO E
GRATUITO de imagens, sem login, sem chave de API e sem formulário de
solicitação — o equivalente, para imagens, ao que o UCI Machine Learning
Repository é para dados tabulares.

-------------------------------------------------------------------------
POR QUE ESTE REPOSITÓRIO E ESTE DATASET
-------------------------------------------------------------------------
Repositório: Hugging Face Datasets Hub (huggingface.co/datasets).
  É hoje o maior catálogo aberto de datasets de imagem com acesso
  programático direto. Diferente do UCI, não distribui arquivos .zip
  soltos: expõe uma API HTTP pública ("datasets-server") que permite
  baixar linha a linha, filtrando por rótulo, sem puxar o dataset
  inteiro. Isso importa aqui porque o dataset completo passa de 1 GB e
  o TCC precisa de 100 a 150 imagens (seção 7.3).

Dataset: Stanford Cars / Cars196
  KRAUSE, Jonathan; STARK, Michael; DENG, Jia; FEI-FEI, Li. Collecting a
  large-scale dataset of fine-grained cars. In: WORKSHOP ON FINE-GRAINED
  VISUAL CATEGORIZATION (FGVC), CVPR, 2013.
  16.185 imagens, 196 classes de marca/modelo/ano. Uso liberado para fins
  de pesquisa não comercial e educacional — compatível com um TCC.
  [VERIFICAR] antes da entrega: confirme os termos de licença vigentes na
  página oficial do dataset e no cartão do espelho usado, e registre a
  data de acesso na seção 7.3 do TCC.

  O site original da Stanford saiu do ar; este script usa o espelho
  público `tanganke/stanford_cars`, em formato Parquet, que preserva as
  196 classes originais. O espelho é um parâmetro (--dataset), não um
  valor fixo no código, justamente porque espelhos mudam.

-------------------------------------------------------------------------
POR QUE ESTE DATASET SERVE AO PROBLEMA DO TCC — E ONDE ELE NÃO SERVE
-------------------------------------------------------------------------
A seção 7.3 exige três tipos de par. Este dataset cobre dois:

  [COBRE] Pares positivos de degradação
      imagem original x suas versões degradadas. Qualquer foto serve;
      quem gera esses pares é o degradar.py.

  [COBRE BEM] Pares negativos DIFÍCEIS
      Este é o ponto forte, e o motivo real da escolha. As 196 classes
      são de granularidade fina (ex.: "Dodge Dakota Club Cab 2007"),
      então duas imagens da MESMA classe são dois veículos FÍSICOS
      DISTINTOS, do mesmo modelo e ano. Filtrando também pela cor
      estimada, obtém-se exatamente o caso que o Quadro 5 do TCC aponta
      como ameaça à validade: "limiar otimista por ausência de pares
      negativos difíceis". Aqui eles vêm de graça, em quantidade.
      É também o análogo visual da ambiguidade B/8, O/0 que Du et al.
      (2013) relatam no reconhecimento de caracteres (seção 6.1).

  [NÃO COBRE] Pares positivos de CAPTURA
      O dataset tem uma foto por veículo físico. Não há duas capturas do
      mesmo carro em ângulos ou momentos diferentes. Essa lacuna é real e
      deve ser declarada: os pares de captura continuam dependendo da
      captura própria prevista na seção 7.3, ou de um dataset de
      reidentificação veicular (VeRi-776, VehicleID, VRIC), que exigem
      formulário de solicitação e por isso não são automatizáveis aqui.
      Consequência prática: com este banco você mede ROBUSTEZ e
      DISCRIMINAÇÃO, mas ainda não mede REIDENTIFICAÇÃO propriamente
      dita. Não apresente um resultado como se fosse o outro.

Outras limitações que precisam ir para a seção 7.10 (ameaças à validade):
  - Sem anotação de ângulo, iluminação, distância ou dispositivo. As
    colunas correspondentes da ficha saem como "nao_informado", e isso é
    mais honesto do que preencher com suposição.
  - São fotos de catálogo e de web, não capturas de câmera de vigilância.
    Tendem a ser mais limpas e mais bem enquadradas do que o cenário
    operacional descrito na Problematização. O banco público serve para
    calibrar e comparar algoritmos; o banco próprio serve para validar
    no cenário real. Os dois se complementam, nenhum substitui o outro.
  - O espelho em Parquet não carrega as caixas delimitadoras (bounding
    boxes) do devkit original. O recorte da região do veículo exigido
    pela seção 7.4 é feito por estimativa, no recortar_veiculo.py, e não
    por anotação humana — com a margem de erro que isso implica.
  - Parte das imagens vem de anúncios e traz marca d'água de revenda
    sobreposta ("SOLD", logotipo do site). Marca d'água é estrutura de
    alta frequência gravada na imagem: ela entra no hash e pode inflar
    artificialmente a semelhança entre dois veículos que só têm em comum
    o site de origem. Vale inspecionar o banco e descartar esses casos,
    ou registrar quantos sobraram.

-------------------------------------------------------------------------
USO
-------------------------------------------------------------------------
    # ver as 196 classes disponíveis, com quantas imagens cada uma tem
    python baixar_dataset.py --listar-modelos

    # banco padrão: 25 modelos x 4 veículos = 100 imagens (seção 7.3)
    python baixar_dataset.py

    # banco maior, dentro da faixa de 100 a 150 imagens do TCC
    python baixar_dataset.py --n-modelos 30 --por-modelo 5

Saída:
    data/originals/scNNNvMM.jpg          uma imagem por veículo
    data/documentacao_banco_imagens.csv  ficha de cada imagem (seção 7.3)

Convenção de nome: sc<classe>v<instancia>, ex. sc090v03.
  "sc" = stanford cars (marca a origem, para não misturar com foto sua)
  "090" = índice da classe marca/modelo/ano no dataset
  "03"  = terceiro veículo daquela classe
Não usa "__" porque esse separador é reservado pelo degradar.py.
"""

import argparse
import csv
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image

# ---------------------------------------------------------------------
# CONFIGURAÇÃO DE ACESSO AO REPOSITÓRIO
# ---------------------------------------------------------------------

API = "https://datasets-server.huggingface.co"
DATASET_PADRAO = "tanganke/stanford_cars"
SPLIT_PADRAO = "train"

# Semente fixa: a seleção de quais modelos entram no banco precisa ser
# reproduzível por terceiros, mesma exigência que a seção 7.4 impõe às
# degradações estocásticas. Rodar duas vezes tem que dar o mesmo banco.
SEMENTE_PADRAO = 42

# A API é pública mas tem cache: a primeira consulta a uma fatia ainda
# não materializada responde 500 enquanto o servidor a prepara. Não é
# erro de código nem falta de permissão — é só esperar e repetir.
TENTATIVAS = 5
ESPERA_INICIAL_S = 3

CABECALHOS = {
    "User-Agent": "TCC-hashing-perceptual-identificacao-veicular/1.0 (uso academico)"
}


def _requisitar(url, tentativas=TENTATIVAS, binario=False):
    """
    GET com repetição e espera progressiva.

    Devolve bytes (binario=True) ou o JSON já convertido em dict.
    Repete em 5xx e em erro de rede; desiste em 4xx, que indica pedido
    malformado e não vai melhorar com repetição.
    """
    espera = ESPERA_INICIAL_S
    ultimo_erro = None

    for tentativa in range(1, tentativas + 1):
        try:
            requisicao = urllib.request.Request(url, headers=CABECALHOS)
            with urllib.request.urlopen(requisicao, timeout=90) as resposta:
                conteudo = resposta.read()
            return conteudo if binario else json.loads(conteudo)

        except urllib.error.HTTPError as erro:
            ultimo_erro = erro
            if 400 <= erro.code < 500:
                raise RuntimeError(
                    f"O repositório recusou a consulta (HTTP {erro.code}).\n"
                    f"URL: {url}\n"
                    "Verifique o nome do dataset e do split passados por argumento."
                ) from erro
            print(f"    [repetindo] HTTP {erro.code}, tentativa {tentativa}/{tentativas}...")

        except Exception as erro:  # timeout, DNS, conexão recusada
            ultimo_erro = erro
            print(f"    [repetindo] {type(erro).__name__}, tentativa {tentativa}/{tentativas}...")

        if tentativa < tentativas:
            time.sleep(espera)
            espera *= 2  # espera progressiva: 3s, 6s, 12s, 24s

    raise RuntimeError(
        f"Falhou após {tentativas} tentativas. Último erro: {ultimo_erro}\n"
        "Se persistir, confira sua conexão ou tente novamente mais tarde: a API\n"
        "do Hugging Face passa por manutenção ocasional."
    )


def obter_nomes_das_classes(dataset):
    """
    Lê os nomes das 196 classes de marca/modelo/ano.

    O rótulo vem do dataset como inteiro (0 a 195); é este endpoint que
    traduz o inteiro para "Dodge Dakota Club Cab 2007", que é o texto que
    vai para a coluna modelo_aproximado da ficha.
    """
    url = f"{API}/info?dataset={urllib.parse.quote(dataset, safe='')}"
    info = _requisitar(url)

    configuracoes = info.get("dataset_info", {})
    if not configuracoes:
        raise RuntimeError(f"O dataset '{dataset}' não expôs metadados de configuração.")

    primeira = next(iter(configuracoes.values()))
    rotulo = primeira.get("features", {}).get("label", {})
    nomes = rotulo.get("names") if isinstance(rotulo, dict) else None

    if not nomes:
        raise RuntimeError(
            f"O dataset '{dataset}' não tem uma coluna 'label' com nomes de classe.\n"
            "Este script depende disso para montar os pares negativos difíceis."
        )

    # Dependendo do dataset, 'names' vem como lista ou como dict {"0": "..."}.
    if isinstance(nomes, dict):
        nomes = [nomes[chave] for chave in sorted(nomes, key=int)]
    return nomes


def consultar_classe(dataset, split, indice_classe, quantidade):
    """
    Pede ao repositório as N primeiras imagens de uma classe.

    Usa o endpoint /filter, que faz a filtragem no servidor. Sem ele
    seria preciso baixar as 8.144 linhas do split e filtrar localmente —
    exatamente o que se quer evitar.
    """
    condicao = urllib.parse.quote(f'"label"={indice_classe}', safe="")
    url = (
        f"{API}/filter"
        f"?dataset={urllib.parse.quote(dataset, safe='')}"
        f"&config=default&split={split}"
        f"&where={condicao}&offset=0&length={quantidade}"
    )
    resposta = _requisitar(url)
    return resposta.get("rows", []), resposta.get("num_rows_total", 0)


# ---------------------------------------------------------------------
# PREENCHIMENTO AUTOMÁTICO DA FICHA (seção 7.3 do TCC)
# ---------------------------------------------------------------------

# Palavras de carroceria presentes nos nomes das classes do Stanford Cars.
# Servem para preencher a coluna 'categoria' da ficha sem chute: se a
# palavra está no nome da classe, é informação do próprio dataset.
CATEGORIAS = [
    ("Convertible", "conversivel"),
    ("Hatchback", "hatch"),
    ("Minivan", "minivan"),
    ("Wagon", "perua"),
    ("Sedan", "sedan"),
    ("Coupe", "cupe"),
    ("SUV", "suv"),
    ("Van", "van"),
    ("Cab", "picape"),
    ("Crew", "picape"),
]


def inferir_categoria(nome_classe):
    """Deduz a categoria da carroceria a partir do nome da classe."""
    for palavra, categoria in CATEGORIAS:
        if palavra.lower() in nome_classe.lower():
            return categoria
    return "nao_informado"


def inferir_marca(nome_classe):
    """
    Primeira palavra do nome da classe, com o caso de marcas compostas
    tratado à parte (Aston Martin, Land Rover, AM General...).
    """
    compostas = ["Aston Martin", "Land Rover", "AM General", "Rolls-Royce"]
    for marca in compostas:
        if nome_classe.startswith(marca):
            return marca
    return nome_classe.split()[0]


def estimar_cor_predominante(caminho_imagem):
    """
    Estima a cor predominante do veículo, delegando a visao_veiculo.py.

    POR QUE ESSA COLUNA IMPORTA: o par negativo mais difícil do TCC é
    "mesmo modelo E mesma cor". O dataset entrega o modelo; a cor precisa
    sair da própria imagem. Sem essa coluna não há como separar par
    difícil de par fácil na análise, e o limiar sai otimista.

    POR QUE NÃO BASTA OLHAR A IMAGEM INTEIRA: nas fotos deste dataset o
    fundo (asfalto, céu, vegetação, parede) frequentemente ocupa mais
    pixels do que o carro. Estimar a cor sobre a imagem toda devolve a
    cor do cenário. Por isso visao_veiculo.py segmenta o veículo antes.
    A primeira versão deste script usava um recorte central fixo em vez
    de segmentação, e errava a cor na maioria das fotos em que o carro
    não estava centralizado — o que é comum aqui.

    LIMITAÇÃO — LEIA ANTES DE CITAR NO TCC: é heurística, não
    classificador validado. O caso que ela erra de forma sistemática é o
    carro escuro e brilhante refletindo céu aberto, que sai como "azul".
    Confira a coluna cor_predominante a olho antes de sustentar qualquer
    afirmação sobre pares negativos difíceis no texto final. O script
    preenche para você não digitar 100 linhas na mão; conferir continua
    sendo trabalho seu.
    """
    import cv2  # importado aqui para o --listar-modelos não exigir OpenCV
    from visao_veiculo import estimar_cor

    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        return "nao_informado"
    return estimar_cor(imagem)


COLUNAS_FICHA = [
    "identificador_veiculo", "identificador_imagem", "origem", "licenca",
    "resolucao_original", "formato", "angulo_captura", "distancia_aproximada_m",
    "condicao_iluminacao", "periodo_dia", "dispositivo_captura", "marca",
    "modelo_aproximado", "cor_predominante", "categoria", "elementos_distintivos",
    "oclusao_fundo_observacoes",
]


def montar_ficha(identificador, nome_classe, indice_classe, caminho_imagem, dataset):
    """
    Monta a linha da ficha de documentação de uma imagem.

    Segue exatamente as colunas já definidas em
    data/documentacao_banco_imagens.csv, que por sua vez seguem o modelo
    de documentação de Ghahnavieh, Enayati e Raie (2014) adotado na
    seção 7.3 do TCC.

    Campos que o dataset público não informa recebem "nao_informado".
    Isso é deliberado: preencher com suposição inviabilizaria qualquer
    análise por ângulo ou por condição de iluminação mais adiante, e
    pior, a análise pareceria válida.
    """
    with Image.open(caminho_imagem) as imagem:
        largura, altura = imagem.size

    return {
        "identificador_veiculo": identificador,
        # Uma foto por veículo físico neste dataset: identificador de
        # veículo e de imagem coincidem. Quando você acrescentar fotos
        # próprias com duas capturas do mesmo carro, aí eles divergem
        # (carro01 -> carro01_a, carro01_b) e os pares de captura passam
        # a existir.
        "identificador_imagem": identificador,
        "origem": f"{dataset} (Stanford Cars / Cars196, Krause et al., 2013)",
        "licenca": "pesquisa nao comercial - [VERIFICAR termos na fonte antes da entrega]",
        "resolucao_original": f"{largura}x{altura}",
        "formato": "jpg",
        "angulo_captura": "nao_informado",
        "distancia_aproximada_m": "nao_informado",
        "condicao_iluminacao": "nao_informado",
        "periodo_dia": "nao_informado",
        "dispositivo_captura": "nao_informado",
        "marca": inferir_marca(nome_classe),
        "modelo_aproximado": nome_classe,
        "cor_predominante": estimar_cor_predominante(caminho_imagem),
        "categoria": inferir_categoria(nome_classe),
        "elementos_distintivos": "nao_informado",
        # Guarda o índice da classe: é ele que permite ao
        # extrair_e_comparar.py decidir se um par negativo é difícil
        # (mesma classe) ou fácil (classes diferentes).
        "oclusao_fundo_observacoes": f"classe_dataset={indice_classe}",
    }


# ---------------------------------------------------------------------
# ORQUESTRAÇÃO
# ---------------------------------------------------------------------

def listar_modelos(dataset, split):
    """Imprime as classes disponíveis e quantas imagens cada uma tem."""
    nomes = obter_nomes_das_classes(dataset)
    print(f"\n{len(nomes)} classes de marca/modelo/ano em '{dataset}' (split {split}).")
    print("O índice da esquerda é o que aparece no nome dos arquivos (scNNN...).\n")
    for indice, nome in enumerate(nomes):
        print(f"  {indice:3d}  {nome}")
    print(
        "\nPara saber quantas imagens tem uma classe específica, rode o download:\n"
        "o script avisa quando uma classe tem menos veículos do que o pedido."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Baixa um banco de imagens de veículos de repositório público gratuito.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", default=DATASET_PADRAO,
                        help="dataset no Hugging Face Hub (padrão: %(default)s)")
    parser.add_argument("--split", default=SPLIT_PADRAO,
                        help="partição do dataset (padrão: %(default)s)")
    parser.add_argument("--n-modelos", type=int, default=25,
                        help="quantas classes de marca/modelo entram no banco (padrão: %(default)s)")
    parser.add_argument("--por-modelo", type=int, default=4,
                        help="quantos veículos distintos por classe; é isto que gera os "
                             "pares negativos difíceis (padrão: %(default)s)")
    parser.add_argument("--saida", default="../data/originals",
                        help="pasta das imagens originais (padrão: %(default)s)")
    parser.add_argument("--documentacao", default="../data/documentacao_banco_imagens.csv",
                        help="CSV da ficha de documentação (padrão: %(default)s)")
    parser.add_argument("--semente", type=int, default=SEMENTE_PADRAO,
                        help="semente da escolha dos modelos, para reprodutibilidade "
                             "(padrão: %(default)s)")
    parser.add_argument("--limpar", action="store_true",
                        help="apaga as imagens que já estiverem na pasta de saída antes de baixar")
    parser.add_argument("--listar-modelos", action="store_true",
                        help="só lista as classes disponíveis e encerra")
    args = parser.parse_args()

    if args.listar_modelos:
        listar_modelos(args.dataset, args.split)
        return

    print(f"Repositório : Hugging Face Datasets Hub")
    print(f"Dataset     : {args.dataset} (split {args.split})")
    print(f"Banco alvo  : {args.n_modelos} modelos x {args.por_modelo} veículos "
          f"= {args.n_modelos * args.por_modelo} imagens\n")

    print("Lendo a lista de classes do repositório...")
    nomes_classes = obter_nomes_das_classes(args.dataset)
    print(f"  {len(nomes_classes)} classes disponíveis.\n")

    if args.n_modelos > len(nomes_classes):
        raise SystemExit(
            f"Pedido de {args.n_modelos} modelos, mas o dataset só tem {len(nomes_classes)}."
        )

    # Sorteio reprodutível das classes. Sorteia em vez de pegar as N
    # primeiras porque a lista está em ordem alfabética de marca: as 25
    # primeiras seriam quase todas Acura, Aston Martin e Audi, o que
    # concentraria o banco em poucas marcas e em uma faixa estreita de
    # categoria — o oposto da "diversidade planejada e não incidental"
    # exigida pela seção 7.3.
    sorteador = random.Random(args.semente)
    indices_escolhidos = sorted(
        sorteador.sample(range(len(nomes_classes)), args.n_modelos)
    )

    os.makedirs(args.saida, exist_ok=True)

    if args.limpar:
        removidos = 0
        for arquivo in os.listdir(args.saida):
            if arquivo.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                os.remove(os.path.join(args.saida, arquivo))
                removidos += 1
        print(f"{removidos} imagens antigas removidas de {args.saida}\n")

    fichas = []
    total_baixado = 0

    for posicao, indice_classe in enumerate(indices_escolhidos, start=1):
        nome_classe = nomes_classes[indice_classe]
        print(f"[{posicao:2d}/{len(indices_escolhidos)}] classe {indice_classe:3d} — {nome_classe}")

        linhas, total_na_classe = consultar_classe(
            args.dataset, args.split, indice_classe, args.por_modelo
        )

        if total_na_classe < args.por_modelo:
            # Aviso e não erro: o banco fica com menos imagens nessa
            # classe, e isso precisa aparecer no relatório, não ser
            # silenciado.
            print(f"    [aviso] a classe só tem {total_na_classe} imagens; "
                  f"foram pedidas {args.por_modelo}.")

        for instancia, linha in enumerate(linhas, start=1):
            identificador = f"sc{indice_classe:03d}v{instancia:02d}"
            caminho = os.path.join(args.saida, f"{identificador}.jpg")

            url_imagem = linha["row"]["image"]["src"]
            conteudo = _requisitar(url_imagem, binario=True)
            with open(caminho, "wb") as arquivo:
                arquivo.write(conteudo)

            fichas.append(
                montar_ficha(identificador, nome_classe, indice_classe, caminho, args.dataset)
            )
            total_baixado += 1

        print(f"    {len(linhas)} imagens salvas.")

    # --- Ficha de documentação (seção 7.3) ---
    os.makedirs(os.path.dirname(os.path.abspath(args.documentacao)), exist_ok=True)
    with open(args.documentacao, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=COLUNAS_FICHA)
        escritor.writeheader()
        escritor.writerows(fichas)

    # --- Relatório do que foi montado ---
    print(f"\n{'=' * 62}")
    print(f"{total_baixado} imagens salvas em {args.saida}")
    print(f"Ficha de documentação escrita em {args.documentacao}")

    from collections import Counter
    cores = Counter(ficha["cor_predominante"] for ficha in fichas)
    categorias = Counter(ficha["categoria"] for ficha in fichas)

    print("\nDistribuição de cor estimada (confira a olho antes de citar no TCC):")
    for cor, quantidade in cores.most_common():
        print(f"    {cor:16s} {quantidade:3d}")
    print("\nDistribuição de categoria:")
    for categoria, quantidade in categorias.most_common():
        print(f"    {categoria:16s} {quantidade:3d}")

    # Conta os pares negativos difíceis que este banco viabiliza, que é o
    # motivo de ter escolhido este dataset.
    from collections import defaultdict
    por_classe = defaultdict(list)
    for ficha in fichas:
        por_classe[ficha["modelo_aproximado"]].append(ficha["cor_predominante"])

    pares_mesmo_modelo = sum(
        len(lista) * (len(lista) - 1) // 2 for lista in por_classe.values()
    )
    pares_mesmo_modelo_e_cor = 0
    for lista in por_classe.values():
        contagem = Counter(lista)
        pares_mesmo_modelo_e_cor += sum(n * (n - 1) // 2 for n in contagem.values())

    total_pares = total_baixado * (total_baixado - 1) // 2
    print(f"\nPares negativos que este banco produz:")
    print(f"    {total_pares:6d} pares no total (todo veículo contra todo veículo)")
    print(f"    {pares_mesmo_modelo:6d} DIFÍCEIS por modelo (mesma marca/modelo/ano)")
    print(f"    {pares_mesmo_modelo_e_cor:6d} DIFÍCEIS por modelo E cor (o caso mais exigente)")
    print(
        "\nSão esses pares difíceis que impedem o limiar de sair otimista\n"
        "(Quadro 5 do TCC, linha 'limiar otimista por ausência de pares\n"
        "negativos difíceis')."
    )

    print(f"\n{'=' * 62}")
    print("Próximos passos:")
    print("    python degradar.py")
    print("    python extrair_e_comparar.py")
    print("    python analisar.py")
    print(
        "\nLembrete honesto: este banco NÃO tem duas capturas do mesmo veículo,\n"
        "então ele ainda não mede reidentificação. Para isso, acrescente suas\n"
        "fotos próprias (seção 7.3) nomeadas carro01_a.jpg, carro01_b.jpg."
    )


if __name__ == "__main__":
    main()
