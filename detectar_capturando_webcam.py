from ultralytics import YOLO
import cv2
from collections import defaultdict
import numpy as np

# origens possíveis: image, screenshot, URL, video, YouTube, Streams -> ESP32 / Intelbras / Cameras On-Line
# mais informações em https://docs.ultralytics.com/modes/predict/#inference-sources

cap = cv2.VideoCapture(0) # Para usar a webcam padrão
#cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# Usa modelo da Yolo
# Model	    size    mAPval  Speed       Speed       params  FLOPs
#           (pixels) 50-95  CPU ONNX A100 TensorRT   (M)     (B)
#                           (ms)        (ms)
# YOLOv8n	640	    37.3	80.4	    0.99	    3.2	    8.7
# YOLOv8s	640	    44.9	128.4	    1.20	    11.2	28.6
# YOLOv8m	640	    50.2	234.7	    1.83	    25.9	78.9
# YOLOv8l	640	    52.9	375.2	    2.39	    43.7	165.2
# YOLOv8x	640	    53.9	479.1	    3.53	    68.2	257.8

model = YOLO("yolov8n.pt") # Modelo pré-treinado (nano)
# model = YOLO("runs/detect/train/weights/best.pt")  # Carrega o modelo que foi treinado por você


while True:
    success, img = cap.read() # Lê o frame da webcam

    if success:
        img = cv2.resize(img, (640, 480)) # Redimensiona o frame para 640x480 pixels

        # Realiza a detecção de objetos no frame
        results = model.track(img, persist=True, verbose=False)


        # Se houver resultados, processa as detecções
        for result in results:
            # Verifica as detecções com confiança ≥ 50%
            for box in result.boxes:
                cls_id = int(box.cls[0])  # ID da classe (índice da sua classe no .yaml)
                conf = float(box.conf[0])  # Confiança da detecção (0.0 a 1.0)
                if conf >= 0.5:
                    class_name = model.names[cls_id]
                    if class_name.lower() == "classe_a_ser_detectada": # Substitua pelo nome da classe que você deseja detectar
                        print(f"Classe detectada com {conf*100:.1f}% de confiança.")
            img = result.plot() # Plota as detecções no frame

        cv2.imshow("Tela", img) # Exibe o frame com as detecções

    k = cv2.waitKey(1) # Espera por 1 milissegundo para capturar a tecla pressionada
    # Se a tecla 'q' for pressionada, sai do loop
    if k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("desligando")