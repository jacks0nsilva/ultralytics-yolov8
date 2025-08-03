# Detecção de Objetos com YOLOv8

Este é um exemplo de como treinar e utilizar um modelo YOLOv8 para detecção de objetos em tempo real usando uma webcam.

## Requisitos

- Python 3.8 ou superior
  - Bibliotecas: `ultralytics`, `opencv-python`, `numpy`

## Treinamento do Modelo

Para treinar o modelo, você precisa de um conjunto de dados anotado. O formato esperado é o mesmo utilizado pelo YOLOv5, com arquivos `.txt` contendo as anotações para cada imagem.
Após preparar os dados na estrutura correta, você pode iniciar o treinamento executando o arquivo `treino_modelo.py`.

## Uso do Modelo Treinado

Para utilizar o modelo treinado, ajuste o caminho do modelo no arquivo `detectar_capturando_webcam.py` e execute-o. O script irá capturar frames da webcam, realizar a detecção de objetos e exibir os resultados em tempo real.
Exemplo:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
```
