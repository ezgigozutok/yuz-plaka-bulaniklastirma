import gradio as gr
import cv2
from ultralytics import YOLO

model = YOLO("models/yolo26m_face_lp.pt")

def bulaniklastir(im):
    sonuc = im.copy()
    for b in model(im, conf=0.1)[0].boxes.xyxy.cpu().numpy():
        x, y, X, Y = map(int, b)
        r = sonuc[y:Y, x:X]
        if r.size:
            sonuc[y:Y, x:X] = cv2.GaussianBlur(r, (51,51), 0)
    return sonuc

gr.Interface(
    fn=bulaniklastir,
    inputs=gr.Image(type="numpy", label="Orijinal Görüntü"),
    outputs=gr.Image(label="Bulanıklaştırılmış Görüntü"),
    title="Yüz ve Plaka Bulanıklaştırma",
    css="footer {display:none !important;}",
    allow_flagging="never"
).launch(inbrowser=True)
