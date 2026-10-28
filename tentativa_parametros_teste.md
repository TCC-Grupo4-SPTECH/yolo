# Registro do treinamento e da primeira tentativa de teste

## 1. Configuracao do treinamento (`4_treinar.py`)

Esta secao registra a configuracao declarada no script de treinamento. Ela nao
deve ser confundida com os parametros de inferencia do `5_testar.py`.

### Modelo e dados

| Parametro | Valor usado | Funcao |
|---|---|---|
| `MODELO_BASE` | `"yolov8m.pt"` | Pesos iniciais do YOLOv8 medio. O treino parte desses pesos pre-treinados e os ajusta para a classe do dataset. |
| `DATA` | `"dataset/final/data.yaml"` | Arquivo que informa ao Ultralytics os caminhos dos dados e as classes do dataset. |
| `NOME` / argumento `name` | `"arara_yolov8m_neg_exp2"` | Nome deste novo experimento, separado dos resultados anteriores. |

### Hiperparametros passados para `modelo.train()`

| Argumento | Valor | Funcao e efeito esperado |
|---|---:|---|
| `data` | `DATA`, ou seja, `"dataset/final/data.yaml"` | Localiza os dados de treino e validacao. |
| `epochs` | `100` (`EPOCAS`) | Novo limite maximo de epocas. Uma epoca corresponde a uma passagem pelo conjunto de treino; a parada antecipada pode encerrar o treino antes. |
| `imgsz` | `640` (`IMGSZ`) | Tamanho de imagem usado no treinamento. Resolucao maior pode preservar mais detalhes, mas aumenta consumo de memoria e tempo. |
| `batch` | `8` (`BATCH`) | Quantidade de imagens processadas por lote antes das atualizacoes dos pesos. Valores maiores normalmente exigem mais memoria. |
| `device` | `0` se `torch.cuda.is_available()` for verdadeiro; `"cpu"` caso contrario | Seleciona a primeira GPU CUDA disponivel ou a CPU. O valor efetivamente escolhido depende do computador na execucao. |
| `name` | `NOME`, ou seja, `"arara_yolov8m_neg_exp2"` | Identifica a pasta/nome do experimento. |
| `patience` | `20` | Novo numero de epocas sem melhora na metrica monitorada antes da parada antecipada. Com limite de 100 epocas, permite parar antes se a validacao estagnar, em vez de esperar quase todo o treino. |
| `lr0` | `0.003` | Taxa de aprendizado inicial, que controla o tamanho dos ajustes dos pesos no inicio do treino. |
| `warmup_epochs` | `5` | Duracao do aquecimento inicial da taxa de aprendizado e de parametros relacionados ao otimizador. |
| `cos_lr` | `True` | Solicita a agenda de taxa de aprendizado com decaimento cossenoidal ao longo do treino. |
| `plots` | `True` | Solicita a geracao de graficos e artefatos visuais do treinamento/validacao. |

O fluxo tambem verifica se o arquivo indicado por `DATA` existe antes de
iniciar. Se nao existir, imprime a instrucao para executar
`3_preparar_dataset.py` e encerra.

### Parametros nao informados explicitamente

O script nao passa valores explicitos para todas as opcoes internas do
Ultralytics. Por exemplo, nao define diretamente `optimizer`, `momentum`,
`weight_decay`, `lrf`, os pesos dos componentes da funcao de perda, nem os
parametros de aumentacao de dados. Para essas opcoes, a biblioteca usa seus
valores padrao e/ou valores derivados da configuracao do modelo e da versao
instalada.

Assim, a tabela acima lista todos os parametros configurados diretamente pelo
script, mas nao afirma valores para configuracoes internas que o script nao
define. Para registrar os valores efetivos de uma execucao especifica, deve-se
guardar o `args.yaml` gerado na pasta do treino, junto com a versao instalada do
Ultralytics.

### Alteracoes para o experimento 2

- `EPOCAS`: de `60` para `100`, para permitir que o modelo continue aprendendo
  caso ainda haja melhora na validacao depois da epoca 60.
- `patience`: de `50` para `20`, para interromper o treino se a metrica de
  validacao ficar sem melhora por um periodo significativo. O valor anterior
  era proximo ao limite total de epocas e oferecia pouca oportunidade de
  parada antecipada.
- `NOME`: para `"arara_yolov8m_neg_exp2"`, identificando uma nova execucao e
  facilitando a comparacao com os pesos anteriores.

Os demais hiperparametros de otimizacao foram mantidos (`lr0=0.003`,
`warmup_epochs=5` e `cos_lr=True`), pois os resultados fornecidos nao incluem
curvas de perda ou metricas por epoca que justifiquem altera-los. Aumentar
epocas nao garante melhora; compare as curvas de validacao e use os pesos
`best.pt` do experimento.

### Validacao chamada pelo script

Depois de `modelo.train(...)`, o script chama `modelo.val()` sem argumentos
adicionais e imprime:

- `mAP50`: mAP usando IoU de 0.50.
- `mAP50-95`: media de mAP para IoU de 0.50 a 0.95.
- `Precisao` (`metricas.box.mp`).
- `Recall` (`metricas.box.mr`).

Essas metricas avaliam o modelo contra os labels do dataset de validacao
definido em `data.yaml`; nao sao calculadas pelas quatro imagens da tentativa
manual registrada abaixo.

## 2. Primeira tentativa de inferencia (`5_testar.py`)

Esta execucao foi um teste qualitativo com quatro imagens, nao uma medicao
formal de precisao, recall ou mAP.

### Configuracao usada na tentativa reportada

| Parametro | Valor |
|---|---|
| Script | `5_testar.py` |
| Entrada | Pasta padrao `teste/` (execucao sem argumento de caminho) |
| Pesos | `runs/best.pt`, conforme o resultado informado; o script procura o `best.pt` mais recente dentro de `runs/` |
| `CONF` | `0.55` |
| `IOU` | `0.3` |
| `save` | `True` |
| `name` | `"deteccoes_arara"` |
| `exist_ok` | `True` |
| Pasta de saida | `runs/detect/deteccoes_arara/` |

O script tambem tenta enviar as imagens processadas ao bucket S3 configurado
nele; o resultado fornecido nao confirma se esse envio foi concluido.

### Imagens e resultados informados

| Arquivo de entrada | Classe real informada | Resultado do modelo com `CONF = 0.55` |
|---|---|---|
| `Arara.jpg` | Arara-azul | Detectou 1 caixa, confianca exibida `0.82` |
| `bem-te-vi.jpg` | Bem-te-vi, nao e arara | Nao detectou caixa acima do limiar |
| `blue-macaw-icon.png` | Icone/desenho de arara | Detectou 1 caixa, confianca exibida `0.81` |
| `images.jpg` | Tucano, nao e arara | Detectou 1 caixa, confianca exibida `0.80` |

O Ultralytics salvou a previsao do PNG como `blue-macaw-icon.jpg` na pasta de
resultados. As confiancas acima foram fornecidas com duas casas decimais.

## 3. Reavaliacao do limiar de confianca

O limiar foi inicialmente elevado de `0.55` para `0.82`, mas essa mudanca foi
revertida: a arara real teve confianca exibida `0.82` e o tucano `0.80`. Com
valores arredondados a duas casas, nao ha base para concluir que `0.82` manteria
a deteccao correta e rejeitaria o tucano. Por isso, `5_testar.py` voltou a
`CONF = 0.55`, preservando a deteccao enquanto o modelo e avaliado melhor.

`CONF` nao substitui o aprendizado de diferencas entre especies. Para reduzir
falsos positivos de tucanos, o ajuste deve ser avaliado apos treinar com
negativas representativas e verificar se elas estao de fato no dataset usado.
Depois, um conjunto de validacao rotulado com araras e nao-araras permite
escolher um limiar que equilibre falsos positivos e falsos negativos. `IOU`
continua em `0.3`, pois as observacoes nao indicaram caixas duplicadas.

O novo treinamento ainda precisa ser executado; nao ha metricas do experimento
2 neste registro.
