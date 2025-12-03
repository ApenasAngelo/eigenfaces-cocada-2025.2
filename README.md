# Reconhecimento Facial e Compressão de Imagens via PCA

## Requisitos

```bash
pip install -r requirements.txt
```

## Configuração

1. Copie o arquivo `.env.example` para `.env`:

   ```bash
   cp .env.example .env
   ```

2. Edite o arquivo `.env` com os caminhos corretos para suas imagens e datasets.

## Preparação do dados

### Passo 1: Mover imagens de subpastas

Um dos datasets possui imagens organizadas em subpastas, use o script `move.py` para movê-las todas para a pasta raiz:

```bash
python utils/move.py <diretório_do_dataset>
```

Este script:

- Move todos os arquivos das subpastas para a pasta raiz
- Resolve conflitos de nome automaticamente
- Remove as subpastas vazias após a movimentação

### Passo 2: Converter arquivos PGM para PNG

Um dos datasets possui imagens no formato `.pgm` (como do dataset Yale Faces), converta-as para `.png`:

```bash
python utils/pgm2png.py <pasta_entrada> <pasta_saida>
```

Este script:

- Converte todos os arquivos `.pgm` da pasta de entrada
- Salva os arquivos convertidos como `.png` na pasta de saída

### Passo 3: Juntar os datasets

Após a conversão, mova manualmente todas as imagens PNG para uma única pasta.

### Passo 4: Redimensionar as imagens

Use o script `resize.py`:

```bash
python utils/resize.py <pasta_entrada> <pasta_saida> <largura> <altura>
```

Exemplo para o tamanho padrão do projeto (160x240):

```bash
python utils/resize.py dataset_unificado dataset_resized 160 240
```

> **Nota:** O redimensionamento pode causar um leve esticamento nas imagens que não têm a proporção original. Isso não afeta significativamente o funcionamento do algoritmo de eigenfaces.

## Uso

Execute o script principal:

```bash
python main.py
```

### Menu Interativo

```
[1] Exibir face média
[2] Salvar face média
[3] Exibir eigenfaces
[4] Salvar eigenfaces
[5] Exibir aproximação de imagem
[6] Salvar aproximação de imagem
[7] Exibir classificação de imagens
[8] Salvar classificação de imagens
[9] Exibir reconhecimento facial
[10] Salvar reconhecimento facial
[0] Sair
```
