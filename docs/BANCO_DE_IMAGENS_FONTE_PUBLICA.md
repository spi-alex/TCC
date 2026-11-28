# Banco de imagens a partir de repositório público

Documento de trabalho — material de apoio ao TCC I
Alexandre Martins Silva · IFMA Campus Timon

Registra qual repositório público foi escolhido para montar o banco de imagens
da seção 7.3, por quê, o que ele cobre e o que não cobre, e o que a primeira
execução completa da pipeline já produziu.

---

## 1. O repositório: qual é o "UCI de imagens"

O UCI Machine Learning Repository praticamente não tem datasets de imagem — ele
nasceu para dados tabulares. O papel equivalente, para imagem, está dividido
entre alguns catálogos. Estes foram os considerados:

| Repositório | Acesso | Por que foi ou não escolhido |
|---|---|---|
| **Hugging Face Datasets Hub** | Livre, sem login, com API HTTP pública | **Escolhido.** É o único da lista que permite baixar imagem a imagem, filtrando por rótulo, sem puxar o dataset inteiro. Decisivo aqui: o dataset completo passa de 1 GB e o TCC precisa de 100 a 150 imagens. |
| Kaggle Datasets | Exige conta e chave de API | Acervo grande, mas a autenticação inviabiliza um script que terceiros possam rodar direto para reproduzir o trabalho. |
| Roboflow Universe | Livre, com conta | Voltado a detecção de objetos: as imagens vêm anotadas com caixas, mas quase sempre recortadas de vídeo de trânsito, com resolução baixa e sem rótulo de marca/modelo. |
| Open Images (Google) | Livre | Tem a classe "car", mas sem granularidade de modelo — não serve para montar pares negativos difíceis. |
| Zenodo / Figshare | Livre | Hospedam datasets de artigos, um a um. Sem catálogo navegável nem API uniforme; serve para buscar um dataset específico, não para escolher. |
| VeRi-776, VehicleID, VeRi-Wild, CompCars | **Formulário de solicitação** | São os datasets tecnicamente ideais (têm identidade de veículo, ou seja, várias fotos do mesmo carro). Ficam como pendência: exigem pedido por e-mail institucional e não podem ser automatizados. Ver seção 5. |
| VRIC (Queen Mary) | Link direto do Google Drive | Tem identidade de veículo, mas as imagens são recortes de vigilância de resolução muito baixa, e o download por script é instável. Alternativa de segundo plano. |

## 2. O dataset escolhido

**Stanford Cars (Cars196)**

> KRAUSE, Jonathan; STARK, Michael; DENG, Jia; FEI-FEI, Li. Collecting a
> large-scale dataset of fine-grained cars. In: WORKSHOP ON FINE-GRAINED VISUAL
> CATEGORIZATION (FGVC), CVPR, 2013.

- 16.185 imagens, **196 classes de marca/modelo/ano** (ex.: "Audi S4 Sedan 2012"
  e "Audi S4 Sedan 2007" são classes diferentes).
- Uso liberado para pesquisa **não comercial e educacional** — compatível com um TCC.
- O site original da Stanford saiu do ar. O script usa o espelho público
  `tanganke/stanford_cars`, em Parquet, que preserva as 196 classes.

> **[VERIFICAR] antes da entrega.** Confirme os termos de licença vigentes na
> fonte, registre a data de acesso, e cite tanto o artigo original quanto o
> espelho efetivamente usado. Espelho não é fonte primária: citar só o espelho
> tira o crédito de quem construiu o dataset; citar só o original esconde de onde
> os arquivos realmente vieram.

### Por que este dataset, e não outro

A escolha não foi por conveniência de download. Foi pelo que o rótulo permite
montar.

A seção 7.3 do TCC exige três tipos de par. Este dataset cobre dois:

| Tipo de par | Cobertura | Observação |
|---|---|---|
| Positivos de **degradação** (imagem × versão degradada) | **Sim** | Qualquer foto serve; quem os gera é o `degradar.py`. |
| Negativos **difíceis** (veículos distintos, mesmo modelo e cor) | **Sim, com folga** | É o ponto forte. Duas imagens da mesma classe são dois carros **físicos distintos** do mesmo modelo e ano. |
| Positivos de **captura** (duas fotos do mesmo veículo) | **Não** | Uma foto por veículo. Continua dependendo de captura própria ou de dataset de reidentificação. |

O segundo item é o que justifica a escolha. O Quadro 5 do TCC lista como ameaça à
validade o *"limiar otimista por ausência de pares negativos difíceis"*, e propõe
como mitigação a inclusão deliberada de veículos de mesmo modelo e cor. Este
dataset entrega esses pares aos milhares, com o rótulo já pronto.

É também o análogo visual de uma observação de Du et al. (2013), citada na seção
6.1: os erros de reconhecimento de caracteres concentram-se nos pares de grafia
semelhante (B/8, O/0, I/1). Em identificação veicular, o erro se concentra nos
veículos de mesmo modelo e mesma cor. Em ambos os casos, avaliar sem incluir os
casos difíceis produz um número que não descreve a operação real.

## 3. Como reproduzir

```bash
cd src

python baixar_dataset.py --listar-modelos          # ver as 196 classes
python baixar_dataset.py                           # 25 modelos x 4 veículos = 100 imagens
python degradar.py                                 # 27 degradações por imagem
python extrair_e_comparar.py                       # hashes + distâncias + dificuldade dos pares
python analisar.py                                 # estatística, limiares, gráficos
```

A seleção de quais das 196 classes entram no banco é sorteada com **semente fixa**
(`--semente 42`), pela mesma razão que a seção 7.4 exige semente fixa nas
degradações: rodar duas vezes precisa dar o mesmo banco. O sorteio é intencional —
pegar as 25 primeiras classes traria quase só Acura, Aston Martin e Audi, porque a
lista está em ordem alfabética.

**Espaço em disco:** 100 imagens originais ocupam ~9 MB; as 2.700 versões
degradadas ocupam **~610 MB**. O fator é 27× por construção da matriz. Planeje o
disco antes de aumentar o banco para 150 imagens.

## 4. Primeira execução completa — o que já se sabe

Banco: 100 imagens, 25 modelos × 4 veículos. Sem recorte do veículo. Partição
única (ainda sem separação calibração/teste). **Resultados preliminares**, úteis
para orientar as decisões seguintes, não para reportar como resultado final.

### 4.1. Distância média por fator de degradação

| Fator | aHash | dHash | pHash |
|---|---|---|---|
| A — desfoque | 0,0010 | 0,0025 | 0,0021 |
| A — redimensionamento | 0,0019 | 0,0049 | 0,0027 |
| B — recompressão em ciclos | 0,0008 | 0,0056 | 0,0030 |
| B — compressão JPEG | 0,0027 | 0,0102 | 0,0038 |
| A — ruído impulsivo | 0,0038 | 0,0198 | 0,0076 |
| A — ruído gaussiano | 0,0043 | 0,0194 | 0,0085 |
| **C — rotação** | 0,0684 | 0,1239 | 0,1272 |
| **A — brilho** | 0,1186 | 0,1744 | 0,1535 |
| **C — recorte de bordas** | 0,2171 | 0,3211 | 0,3323 |

Quatro leituras, todas com destino no texto do TCC:

**(a) O eixo geométrico é o mais destrutivo, e por uma margem grande.** Rotação e
recorte de bordas produzem distâncias uma ordem de grandeza acima das de
compressão. Isso **confirma quantitativamente** a Frente C do documento de
contrapontos: Zeng Jie (2013) reporta taxa de erro de bits de 15,70% para rotação
de 3° e 23,39% para 5°; aqui, rotações de 2°, 4° e 7° produzem média de 12,4% a
12,7% no pHash e dHash — mesma ordem de grandeza, obtida de forma independente. É
um resultado que ancora a discussão em duas fontes que concordam.

**(b) O eixo de transmissão é praticamente inofensivo.** Compressão JPEG e
recompressão em ciclos ficam abaixo de 0,011 em todos os algoritmos. A hipótese da
seção 8 sobre a robustez do pHash a compressão se confirma — mas com a ressalva de
que **todos** os três resistem bem, então compressão não é o que distingue os
algoritmos entre si.

**(c) A hipótese sobre brilho foi REFUTADA nesta execução.** A seção 8 prevê
"vantagem esperada do dHash sobre o aHash em alterações uniformes de brilho, dada
a natureza relacional de sua construção". O medido foi o contrário: aHash 0,1186
contra dHash 0,1744. A explicação provável está no **ceifamento (clipping)**: a
degradação de brilho é um deslocamento aditivo que satura em 0, e a saturação
destrói as diferenças entre pixels vizinhos — que é justamente a informação que o
dHash usa. Um deslocamento aditivo *sem* saturação não alteraria nenhum dos dois.
A seção 8 do TCC já declara que "a confirmação ou refutação dessas hipóteses
constitui, em qualquer dos casos, resultado válido": este é um caso de refutação
com explicação mecanicista, que vale mais do que uma confirmação sem explicação.

**(d) O aHash produz sistematicamente as menores distâncias.** Isso reproduz de
forma independente o achado citado na Frente D dos contrapontos, de que o aHash
tende a produzir as menores distâncias entre imagem original e modificada. Atenção
ao que isso **não** significa: distância menor não é desempenho melhor. O que
importa é a separação entre positivos e negativos, medida pela AUC — e ali os três
ficam próximos.

### 4.2. Efeito dos pares negativos difíceis

Mesma varredura de limiar, mudando apenas quais pares negativos entram:

| Algoritmo | Só pares fáceis (AUC / limiar EER) | Só mesmo modelo e cor (AUC / limiar EER) | Queda de AUC |
|---|---|---|---|
| aHash | 0,9784 / 0,245 | 0,9740 / 0,204 | 0,0045 |
| dHash | 0,9769 / 0,388 | 0,9734 / 0,347 | 0,0035 |
| pHash | 0,9727 / 0,347 | 0,9660 / 0,327 | 0,0067 |

A queda de AUC é pequena, mas o **deslocamento do limiar não é**: em todos os três
algoritmos o limiar de erro igual cai quando os pares difíceis entram. Calibrado só
com pares fáceis, o aHash aceitaria correspondências até 0,245; com pares de mesmo
modelo e cor, o ponto de equilíbrio cai para 0,204. Usar o limiar otimista em
operação significaria aceitar como "mesmo veículo" pares que o experimento
realista já rejeita.

Ressalva de tamanho de amostra: são 58 pares de mesmo modelo e cor contra 4.800
pares fáceis. A estimativa do caso difícil é ruidosa. Aumentar `--por-modelo`
aumenta os pares difíceis quadraticamente e os fáceis apenas linearmente, o que é
o caminho mais barato para reforçar essa parte da análise.

### 4.3. Custo computacional

Tempos medianos de extração por imagem: aHash 3,75 ms, pHash 3,31 ms, dHash 3,08 ms.
São indistinguíveis na prática, e isso é esperado: o custo está dominado pela
decodificação do JPEG e pelo redimensionamento, não pelo algoritmo de hash. Para
que a comparação de custo prevista na seção 7.6 signifique alguma coisa, é preciso
**separar o tempo de decodificação do tempo de hash**, medindo os dois em
separado. Sem isso, a camada 3 (rede neural) vai parecer muito mais lenta apenas
porque o efeito do algoritmo ficará visível lá e não aqui.

## 5. O que este banco não resolve

1. **Não mede reidentificação.** Sem duas capturas do mesmo veículo, o que se mede
   é robustez à degradação e discriminação entre veículos — não a capacidade de
   reconhecer o mesmo carro em outra foto. Não apresente um como o outro.
   Encaminhamento: solicitar VeRi-776 ou VehicleID por e-mail institucional, e em
   paralelo executar a captura própria prevista na seção 7.3.

2. **São fotos de catálogo e de anúncio, não de vigilância.** Bem enquadradas,
   bem iluminadas, com o veículo em destaque. O cenário descrito na
   Problematização — imagem recomprimida vinda de rede social, capturada de
   longe, mal iluminada — não está representado. O banco público serve para
   calibrar e comparar algoritmos; o banco próprio serve para validar no cenário
   real.

3. **Marca d'água.** Parte das imagens vem de sites de revenda e traz sobreposição
   ("SOLD", logotipo). Marca d'água é estrutura gravada na imagem e entra no hash.
   Inspecione o banco e descarte esses casos, ou registre quantos permaneceram.

4. **Sem anotação de ângulo, iluminação, distância ou dispositivo.** Essas colunas
   da ficha saem como `nao_informado`. É deliberado: preencher por suposição
   permitiria uma análise por ângulo que pareceria válida sem ser.

5. **A cor é estimada, não anotada.** O `visao_veiculo.py` segmenta o veículo por
   GrabCut e decide a cor pelo matiz dominante. Em teste manual acertou 5 de 6
   imagens. A falha sistemática é o carro escuro e brilhante refletindo céu aberto,
   classificado como "azul". Como a coluna define quais pares são difíceis,
   **confira a ficha a olho antes de reportar o limiar final**.

6. **A diversidade de cor não é controlada.** No banco gerado saíram 33 prata, 20
   azul, 18 vermelho, 12 preto e apenas 7 branco. A seção 7.3 pede "representação
   equilibrada de veículos brancos e pretos", que são os de menor informação
   cromática distintiva. O sorteio por modelo não controla cor. Corrigir exige
   curadoria manual ou sortear mais modelos e filtrar depois.

7. **O recorte do veículo é estimado.** O `recortar_veiculo.py` usa GrabCut, não
   anotação humana. A escolha é coerente com a tese do trabalho — usar um detector
   treinado para preparar um experimento que existe para questionar o custo do
   aprendizado profundo seria contraditório —, mas a margem de erro precisa ser
   declarada.

## 6. Divergência entre o texto do TCC e o código

Registrada aqui para não passar batido na revisão:

O Quadro 2 da seção 7.4 especifica, para o fator brilho, **"três reduções e três
aumentos de intensidade"**. O `degradar.py` aplica apenas as três reduções
(−25, −55, −90). O aumento de brilho — superexposição, contraluz — não está sendo
testado, embora o texto afirme que está.

São duas saídas possíveis, e a escolha é de projeto, não de implementação:
ajustar o código para seis níveis de brilho (a matriz passa de 27 para 30 versões
por imagem), ou ajustar o texto do Quadro 2 para descrever o que o experimento de
fato faz. Qualquer uma resolve; deixar as duas versões divergentes, não.

## 7. Referências desta etapa

KRAUSE, Jonathan; STARK, Michael; DENG, Jia; FEI-FEI, Li. Collecting a large-scale
dataset of fine-grained cars. In: WORKSHOP ON FINE-GRAINED VISUAL CATEGORIZATION
(FGVC), CVPR, 2013. Dataset disponível em espelho público no Hugging Face Datasets
Hub. Acesso em: set. 2026.

ROTHER, Carsten; KOLMOGOROV, Vladimir; BLAKE, Andrew. "GrabCut": interactive
foreground extraction using iterated graph cuts. ACM Transactions on Graphics,
v. 23, n. 3, p. 309–314, 2004. — algoritmo usado em `visao_veiculo.py` para
segmentar o veículo.
