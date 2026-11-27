# TCC — Hashing Perceptual na Identificação Veicular
### Kit inicial de código para colocar a metodologia em prática

Este é um ponto de partida funcional, já testado de ponta a ponta, que
implementa o núcleo do que está descrito no TCC ampliado: extração de
aHash/pHash/dHash, a matriz de degradações da taxonomia (eixos A, B e
C), cálculo de Distância de Hamming normalizada, varredura de limiar e
os primeiros gráficos. Não é o trabalho pronto — é o esqueleto que você
vai preencher com suas fotos reais e evoluir conforme o cronograma do
TCC (seção 9).

## O que já funciona

- `src/hashes.py` — implementa aHash, pHash e dHash do zero (sem
  depender de bibliotecas externas de hashing), então roda em qualquer
  ambiente com OpenCV, NumPy, SciPy e Pillow.
- `src/degradar.py` — aplica as 9 degradações da matriz experimental
  (Quadro 2 do TCC), em 3 níveis cada, com sementes fixas para
  reprodutibilidade.
- `src/extrair_e_comparar.py` — extrai os hashes de todas as imagens
  (originais e degradadas), mede o tempo de extração de cada uma, e
  calcula a Distância de Hamming normalizada para os pares positivos
  (imagem × sua degradação) e negativos (veículo × veículo diferente).
- `src/analisar.py` — estatística descritiva, custo computacional,
  varredura de limiar com AUC, e os gráficos de distância por nível,
  distribuição de pares e curva de desempenho.
- `src/gerar_dataset_teste.py` — gera veículos sintéticos (formas
  coloridas simples) só para validar que a pipeline roda antes de você
  ter fotos reais.
- `src/baixar_dataset.py` — monta um banco de **imagens reais de
  veículos** a partir de um repositório público e gratuito (Hugging Face
  Datasets Hub, dataset Stanford Cars), sem login e sem chave de API, e
  preenche a ficha de documentação da seção 7.3. Os 196 rótulos de
  marca/modelo/ano são o que permite montar **pares negativos difíceis**
  — veículos distintos de mesmo modelo e cor. Ver
  `docs/BANCO_DE_IMAGENS_FONTE_PUBLICA.md`.
- `src/visao_veiculo.py` — segmenta o veículo no quadro (GrabCut),
  estima sua cor predominante e devolve sua caixa delimitadora.
- `src/recortar_veiculo.py` — recorta a região do veículo antes da
  extração do hash, que é a mitigação prevista no Quadro 5 para a ameaça
  "a assinatura pode capturar o fundo da cena em vez do veículo".

## Como rodar agora mesmo, com imagens reais (10 minutos)

Não precisa de foto nenhuma para começar: o banco vem de um repositório
público gratuito.

```bash
cd tcc_pratica
pip install -r requirements.txt

cd src
python baixar_dataset.py       # 100 imagens reais de 25 modelos (25 x 4 veículos)
python degradar.py             # 27 versões degradadas de cada = 2.700 imagens
python extrair_e_comparar.py   # hashes, distâncias e dificuldade dos pares negativos
python analisar.py             # estatística, limiares, AUC e gráficos
```

Depois disso, veja `outputs/resumo_descritivo.csv`,
`outputs/efeito_pares_dificeis.csv`, `outputs/custo_computacional.csv` e
as imagens em `outputs/graficos/`.

Para saber de onde vieram as imagens, o que a licença permite, o que o
banco cobre e o que ele **não** cobre, leia
`docs/BANCO_DE_IMAGENS_FONTE_PUBLICA.md` — inclusive os números da
primeira execução completa.

Avisos práticos: as 2.700 imagens degradadas ocupam cerca de **610 MB**
em disco. E esse banco **não tem duas capturas do mesmo veículo**, então
ele mede robustez e discriminação, mas ainda não mede reidentificação.

### Alternativa: dados sintéticos (2 minutos, sem internet)

```bash
cd src
python gerar_dataset_teste.py --n 10   # cria 10 "veículos" sintéticos
python degradar.py
python extrair_e_comparar.py
python analisar.py
```

Serve só para confirmar que a pipeline roda no seu ambiente.

## Como trocar para o seu banco de imagens de captura própria

O banco público resolve a robustez e a discriminação, mas não os **pares
positivos de captura** (duas fotos do mesmo carro). Esses só saem de foto
sua, ou de um dataset de reidentificação veicular mediante solicitação.
Para acrescentar as suas:

1. Apague o conteúdo de `data/originals/` (ou rode
   `python baixar_dataset.py --limpar` para refazer o banco público).
2. Coloque ali uma foto por veículo, com nome simples e consistente
   (ex.: `carro01.jpg`, `carro02.jpg`, ...). **Importante**: o nome do
   arquivo é o identificador do veículo usado no restante da pipeline,
   e não pode conter `__` (dois underscores), pois esse padrão é
   reservado para separar veículo de degradação nos arquivos gerados.
3. Tarje as placas antes de salvar as imagens (procedimento ético
   descrito na seção 7.3 do TCC) — pode ser feito em qualquer editor
   de imagem, inclusive com um retângulo preto sólido.
4. Preencha `data/documentacao_banco_imagens.csv` com a ficha de cada
   imagem (colunas já vêm no arquivo, conforme a seção 7.3 do TCC).
5. Rode `degradar.py`, `extrair_e_comparar.py` e `analisar.py` na
   sequência, exatamente como no teste com dados sintéticos.

## O que este kit ainda NÃO faz (e você precisa adicionar)

Estes pontos estão descritos na metodologia do TCC mas não estão
implementados aqui — são os próximos passos do seu cronograma:

- **Pares positivos de CAPTURA** (duas fotos do mesmo veículo em
  ângulos ou momentos diferentes) — o script atual só calcula pares
  positivos de *degradação* (imagem × sua versão degradada). Para
  pares de captura, tire duas fotos por veículo e adapte
  `extrair_e_comparar.py` para comparar essas duas fotos entre si
  também (é uma extensão pequena da função `parse_nome_degradado`).
- **Divisão em calibração e teste por veículo** (seção 7.7 do TCC) —
  hoje `analisar.py` usa todos os dados juntos. Antes de reportar
  resultados finais, separe a lista de veículos em duas partes e rode
  a análise duas vezes.
- **Teste de Friedman com comparações post-hoc** para comparar os três
  algoritmos entre si de forma pareada (seção 7.7) — pode ser
  adicionado com `scipy.stats.friedmanchisquare`, que já está
  disponível já que `scipy` é dependência do projeto.
- **Camada 2 (wHash, hash de blocos) e Camada 3 (descritor de rede
  neural pré-treinada)** do comparativo expandido — ainda não
  implementadas; entram depois que o núcleo (camada 1) estiver
  validado com dados reais.
- **Comparação com métricas em escala compatível** quando a camada 3
  entrar (ver seção 7.5 do TCC sobre a incomensurabilidade entre
  Distância de Hamming e similaridade de cosseno) — o código de
  `analisar.py` já foi escrito de propósito em torno de TVP/TFP/AUC,
  que são independentes de escala, então a camada 3 deve se encaixar
  sem precisar reescrever a análise.

## O que já foi resolvido

- **Banco de imagens reais**, de repositório público, com ficha de
  documentação preenchida (`baixar_dataset.py`).
- **Pares negativos difíceis** identificados e analisados em separado —
  a mitigação da ameaça "limiar otimista" do Quadro 5
  (`extrair_e_comparar.py` + `analisar.py`, saída em
  `outputs/efeito_pares_dificeis.csv`).
- **Recorte da região do veículo** antes da extração
  (`recortar_veiculo.py`), com a ressalva de que a região é *estimada*
  por GrabCut, não anotada à mão.

## Ordem sugerida de trabalho, alinhada ao cronograma do TCC

1. Rodar a pipeline sobre o banco público (`baixar_dataset.py` em
   diante) e conferir os números contra as expectativas da seção 8 do
   TCC. **Já feito** — os resultados e as divergências encontradas estão
   em `docs/BANCO_DE_IMAGENS_FONTE_PUBLICA.md`, seção 4.
2. Rodar a pipeline duas vezes, com e sem `recortar_veiculo.py`, e
   comparar as AUC: a diferença mede quanto o fundo contribuía para a
   assinatura.
3. Conferir a olho a coluna `cor_predominante` da ficha, que é estimada
   e define quais pares negativos são difíceis.
4. Decidir a divergência do brilho entre o Quadro 2 e o `degradar.py`
   (ver seção 6 do documento do banco de imagens).
5. Fotografar e documentar o banco de captura própria (seção 7.3), com
   duas fotos por veículo, e solicitar VeRi-776 ou VehicleID.
6. Implementar pares de captura e a divisão calibração/teste por veículo.
7. Adicionar o teste de Friedman.
8. Só então avançar para as camadas 2 e 3.

## Uma observação sobre o código

Cada função tem uma referência, em comentário, à seção do TCC que ela
implementa. Isso é proposital: quando você for escrever o capítulo de
Metodologia com os resultados finais, pode usar o próprio código como
checklist do que já foi descrito no texto e do que ainda precisa ser
alinhado entre os dois documentos.
# TCC
# TCC
