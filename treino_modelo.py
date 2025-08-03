from ultralytics import YOLO

# Ferramenta para marcar as imagens
# https://www.makesense.ai/

def main():
    # Carrega o modelo YOLOv8
    model = YOLO("yolov8n.pt")  # Carrega um modelo pré-treinado (nano) do YOLOv8
    
    # Treina o modelo com os dados especificados
    model.train(data="treino.yaml", epochs=30)  # Treina o modelo com os dados do arquivo .yaml e por X épocas

    metrics = model.val()  # Valida o modelo treinado

if __name__ == '__main__':
    # freeze_support()
    main()
