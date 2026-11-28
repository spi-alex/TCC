"""
visao_veiculo.py

Duas operações de visão computacional que o restante da pipeline usa, e
que fazem mais sentido juntas do que separadas, porque as duas dependem
da mesma coisa: saber ONDE, na imagem, está o veículo.

  1. segmentar_veiculo()  — separa o veículo do fundo da cena.
  2. estimar_cor()        — diz a cor predominante do veículo.
  3. caixa_do_veiculo()   — devolve a caixa delimitadora do veículo.

-------------------------------------------------------------------------
POR QUE ISTO EXISTE
-------------------------------------------------------------------------
Dois itens abertos do TCC passam por aqui.

O primeiro é a primeira linha do Quadro 5 (ameaças à validade): "a
assinatura pode capturar o fundo da cena em vez do veículo". A mitigação
prevista na seção 7.4 é recortar a região do veículo antes de extrair o
hash. Isso exige localizar o veículo.

O segundo é a definição de par negativo difícil (seção 7.3): "veículos de
mesmo modelo e mesma cor". O modelo vem do rótulo do dataset; a cor
precisa sair da imagem. E estimar a cor olhando a imagem inteira não
funciona — o resultado acaba sendo a cor do asfalto, do céu ou da grama,
que muitas vezes ocupam mais pixels do que o carro.

-------------------------------------------------------------------------
MÉTODO ESCOLHIDO, E POR QUE ESTE
-------------------------------------------------------------------------
GrabCut (Rother, Kolmogorov e Blake, 2004), disponível no OpenCV.
Inicializado com um retângulo que cobre quase todo o quadro, ele estima
modelos de cor de frente e de fundo e refina a separação iterativamente.

A escolha é deliberada e tem um custo que precisa ser declarado no TCC:
  - É NÃO SUPERVISIONADO: não precisa de treinamento, de dados rotulados
    nem de GPU. Isso mantém a coerência com a tese do trabalho, que é
    justamente medir o que se consegue sem aprendizado profundo. Usar um
    detector de objetos treinado (YOLO, por exemplo) para preparar as
    imagens de um experimento que existe para questionar o custo do
    aprendizado profundo seria contraditório.
  - É UMA APROXIMAÇÃO: erra quando o fundo tem cor parecida com a do
    carro, quando o carro toca a borda do quadro, e quando há sombra
    forte. Não é anotação manual, e não deve ser apresentado como tal.

Alternativa mais rigorosa, se houver tempo no cronograma: anotar as
caixas à mão em um subconjunto e medir o quanto o GrabCut acerta. Isso
transformaria uma limitação declarada em um número.

-------------------------------------------------------------------------
TESTE RÁPIDO
-------------------------------------------------------------------------
    python visao_veiculo.py ../data/originals/sc028v01.jpg
"""

import sys

import cv2
import numpy as np

# Lado máximo usado internamente pelo GrabCut. O algoritmo é caro e sua
# saída é uma máscara grosseira: rodar em 360px e depois ampliar a
# máscara dá praticamente o mesmo recorte em uma fração do tempo. Em
# imagens de 2048px a diferença é de segundos para menos de um segundo
# por imagem — o que importa quando são 150 imagens.
LADO_INTERNO = 360

# Margem descartada ao inicializar o retângulo do GrabCut. Assume-se que
# a borda da imagem é fundo, o que é verdade na maioria das fotos de
# veículo, mas não em todas (ver docstring de segmentar_veiculo).
MARGEM_PADRAO = 0.06

ITERACOES_PADRAO = 4

# Limiares da classificação de cor. Ficam nomeados aqui, e não soltos no
# meio do código, porque são parâmetros do experimento: se você ajustar
# algum, precisa registrar o valor usado no TCC.
V_MAXIMO_PRETO = 70        # abaixo disto, escuro demais para ter matiz confiável
S_MAXIMO_ACROMATICO = 50   # abaixo disto, o pixel não tem cor definida
FRACAO_ACROMATICA = 0.60   # se a maior parte do veículo é acromática, é branco/prata/preto
V_MINIMO_BRANCO = 185      # acima disto, acromático claro = branco


def segmentar_veiculo(imagem, margem=MARGEM_PADRAO, iteracoes=ITERACOES_PADRAO):
    """
    Devolve uma máscara binária (uint8, 0 ou 255) do mesmo tamanho da
    imagem, com 255 onde o algoritmo julga haver veículo.

    imagem: array BGR, como sai de cv2.imread.

    QUANDO ISTO FALHA — e falha:
      - Carro que encosta na borda do quadro: o retângulo inicial corta
        parte dele, e essa parte vira fundo.
      - Carro branco em frente a parede branca, carro preto em sombra:
        os modelos de cor de frente e fundo ficam parecidos demais.
      - Foto com duas ou mais pessoas/objetos grandes: a máscara pega
        tudo o que se destaca do fundo, não só o veículo.
    Por isso o valor devolvido nunca deve ser usado sem checagem: as
    funções que chamam esta aqui sempre têm um caminho de recuo para o
    caso de a máscara sair vazia ou absurda.
    """
    altura, largura = imagem.shape[:2]

    escala = LADO_INTERNO / max(altura, largura)
    if escala < 1.0:
        pequena = cv2.resize(
            imagem,
            (max(1, int(largura * escala)), max(1, int(altura * escala))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        pequena = imagem  # imagem já é pequena, não vale a pena reduzir

    alt_p, larg_p = pequena.shape[:2]
    mascara = np.zeros((alt_p, larg_p), np.uint8)

    # Retângulo inicial: tudo menos a moldura externa. É a inicialização
    # padrão do GrabCut quando não há caixa anotada disponível.
    retangulo = (
        int(larg_p * margem),
        int(alt_p * margem),
        int(larg_p * (1 - 2 * margem)),
        int(alt_p * (1 - 2 * margem)),
    )

    modelo_fundo = np.zeros((1, 65), np.float64)
    modelo_frente = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            pequena, mascara, retangulo,
            modelo_fundo, modelo_frente,
            iteracoes, cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error:
        # Imagem degenerada (uniforme demais, ou minúscula). Recuo: trata
        # a imagem inteira como veículo, que é o comportamento anterior à
        # existência deste módulo.
        return np.full((altura, largura), 255, np.uint8)

    binaria = np.where(
        (mascara == cv2.GC_FGD) | (mascara == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    # Se a segmentação devolveu quase nada ou quase tudo, ela não separou
    # coisa alguma: melhor usar a imagem inteira e dizer isso, do que
    # confiar em um recorte sem sentido.
    ocupacao = binaria.mean() / 255.0
    if ocupacao < 0.03 or ocupacao > 0.97:
        return np.full((altura, largura), 255, np.uint8)

    return cv2.resize(binaria, (largura, altura), interpolation=cv2.INTER_NEAREST)


def caixa_do_veiculo(imagem, folga=0.03, mascara=None):
    """
    Caixa delimitadora (x1, y1, x2, y2) da região do veículo.

    folga: proporção do lado acrescentada em cada direção, para o recorte
    não cortar rente à lataria. Um pouco de folga é intencional: cortar
    rente remove o contorno externo do veículo, que é exatamente a
    informação de borda que o dHash usa (seção 6.3.3).
    """
    if mascara is None:
        mascara = segmentar_veiculo(imagem)

    linhas, colunas = np.where(mascara > 0)
    if len(linhas) == 0:
        altura, largura = imagem.shape[:2]
        return 0, 0, largura, altura

    altura, largura = imagem.shape[:2]
    margem_x = int(largura * folga)
    margem_y = int(altura * folga)

    x1 = max(0, int(colunas.min()) - margem_x)
    y1 = max(0, int(linhas.min()) - margem_y)
    x2 = min(largura, int(colunas.max()) + margem_x)
    y2 = min(altura, int(linhas.max()) + margem_y)

    # Recorte degenerado (muito fino): devolve a imagem inteira.
    if x2 - x1 < largura * 0.15 or y2 - y1 < altura * 0.15:
        return 0, 0, largura, altura

    return x1, y1, x2, y2


def estimar_cor(imagem, mascara=None):
    """
    Estima a cor predominante do veículo. Devolve uma string.

    ORDEM DAS DECISÕES — importa, e é esta por um motivo:

      1. ESCURO PRIMEIRO. Em pixel escuro o matiz é ruído: um preto
         fosco e um azul-marinho têm matizes que oscilam com qualquer
         reflexo. Então, se a mediana de valor está abaixo de
         V_MAXIMO_PRETO, decide-se "preto" antes de olhar matiz.

      2. ACROMÁTICO DEPOIS. Se a maior parte dos pixels do veículo tem
         saturação baixa, é branco, prata ou cinza. Branco e preto são
         justamente os casos que a seção 7.3 manda representar em
         equilíbrio no banco, por terem a menor informação cromática
         distintiva — são os veículos em que o hash tem menos de onde se
         segurar, e por isso os pares negativos mais difíceis de todos.

      3. MATIZ POR ÚLTIMO, e por histograma ponderado por saturação, não
         por mediana. Um pixel muito saturado carrega mais informação de
         cor do que um pixel lavado, e a ponderação reflete isso. A
         mediana simples do matiz é facilmente puxada por vidros e
         sombras, que ocupam área grande.

    FALHA CONHECIDA, para a seção 7.10: carro escuro e muito brilhante
    (preto metálico, cinza-chumbo polido) refletindo céu aberto tende a
    ser classificado como "azul". A superfície realmente está azul na
    imagem; o problema é que a cor do carro e a cor refletida não são
    separáveis por estatística de pixel. Confira essas linhas da ficha
    a olho antes de usar no texto final.
    """
    if mascara is None:
        mascara = segmentar_veiculo(imagem)

    selecao = mascara > 0
    if selecao.sum() < 50:
        selecao = np.ones(mascara.shape, dtype=bool)

    hsv = cv2.cvtColor(imagem, cv2.COLOR_BGR2HSV)
    matiz = hsv[:, :, 0][selecao].astype(np.float32)       # 0 a 179 no OpenCV
    saturacao = hsv[:, :, 1][selecao].astype(np.float32)   # 0 a 255
    valor = hsv[:, :, 2][selecao].astype(np.float32)       # 0 a 255

    # 1. Escuro
    if float(np.median(valor)) < V_MAXIMO_PRETO:
        return "preto"

    # 2. Acromático
    acromaticos = saturacao < S_MAXIMO_ACROMATICO
    if float(acromaticos.mean()) > FRACAO_ACROMATICA:
        return "branco" if float(np.median(valor)) > V_MINIMO_BRANCO else "prata_cinza"

    # 3. Matiz dominante, ponderado por saturação
    cromaticos = ~acromaticos
    if cromaticos.sum() < 50:
        return "prata_cinza"

    histograma, _ = np.histogram(
        matiz[cromaticos], bins=36, range=(0, 180), weights=saturacao[cromaticos]
    )
    centro_do_pico = int(np.argmax(histograma)) * 5 + 2.5

    if centro_do_pico < 10 or centro_do_pico >= 170:
        return "vermelho"
    if centro_do_pico < 23:
        return "laranja_marrom"
    if centro_do_pico < 35:
        return "amarelo_dourado"
    if centro_do_pico < 85:
        return "verde"
    if centro_do_pico < 100:
        return "ciano"
    if centro_do_pico < 130:
        return "azul"
    return "roxo_rosa"


def analisar_arquivo(caminho):
    """Roda segmentação, cor e caixa sobre um arquivo. Devolve um dict."""
    imagem = cv2.imread(caminho)
    if imagem is None:
        return None

    mascara = segmentar_veiculo(imagem)
    return {
        "caminho": caminho,
        "resolucao": f"{imagem.shape[1]}x{imagem.shape[0]}",
        "cor": estimar_cor(imagem, mascara),
        "caixa": caixa_do_veiculo(imagem, mascara=mascara),
        "ocupacao_veiculo": round(float(mascara.mean() / 255.0), 3),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python visao_veiculo.py caminho/para/imagem.jpg [outra.jpg ...]")
        sys.exit(1)

    for caminho in sys.argv[1:]:
        resultado = analisar_arquivo(caminho)
        if resultado is None:
            print(f"[erro] não consegui abrir {caminho}")
            continue
        print(
            f"{caminho}\n"
            f"    resolução        : {resultado['resolucao']}\n"
            f"    cor estimada     : {resultado['cor']}\n"
            f"    caixa do veículo : {resultado['caixa']}\n"
            f"    fração da imagem ocupada pelo veículo: {resultado['ocupacao_veiculo']}"
        )
