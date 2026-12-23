# Dados

Este diretório não contém dados brutos. O conjunto usado no projeto é o **Amazon
Software Reviews**, publicado pelo Stanford Network Analysis Project (SNAP) como
parte do *Amazon Review Data* (2013):

- Página oficial: <https://snap.stanford.edu/data/web-Amazon.html>
- Citação: J. McAuley and J. Leskovec. *Hidden Factors and Hidden Topics:
  Understanding Rating Dimensions with Review Text.* RecSys, 2013.
- Arquivo: `Software.txt.gz`, com 95.084 avaliações de 11.234 produtos. O formato
  original é uma sequência de registros `chave: valor` separados por linhas em
  branco, não um CSV.

O [notebook](../notebooks/amazon-reviews-sentiment-rating.ipynb) baixa o
`Software.txt.gz` em tempo de execução, a partir de
`https://snap.stanford.edu/data/amazon/Software.txt.gz`, quando não encontra uma
cópia local. O arquivo é gravado no diretório de execução e está no
[.gitignore](../.gitignore); ele não é distribuído neste repositório.

Os dados são de terceiros: este projeto não redistribui o arquivo nem amostras do
conjunto, e o uso segue os termos divulgados pela origem. Consulte a página do
SNAP antes de reutilizar os dados. A descrição do projeto está no
[README principal](../README.md).
