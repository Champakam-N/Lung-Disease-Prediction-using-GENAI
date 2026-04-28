# ===================== IMPORTS =====================
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import torch

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from tensorflow.keras.models import load_model
from tensorflow.keras.applications import ResNet50
from transformers import BartTokenizer, BartModel

# ===================== LOAD MODEL =====================
model = load_model("lung_multimodal_model.h5")

resnet = ResNet50(
    weights="resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5",
    include_top=False,
    pooling='avg'
)

tokenizer = BartTokenizer.from_pretrained('facebook/bart-base')
bart_model = BartModel.from_pretrained('facebook/bart-base')

# ===================== CLASS MAP =====================
class_map = {
    0: "COVID19",
    1: "NORMAL",
    2: "PNEUMONIA",
    3: "TB"
}

selected_image_path = None

# ===================== VALIDATION =====================
def is_valid_clinical(age, fever, cough, oxygen):
    try:
        age = int(age)
        fever = int(fever)
        cough = int(cough)
        oxygen = int(oxygen)
    except:
        return False, "All inputs must be numbers"

    if not (1 <= age <= 99):
        return False, "Age must be 1–99"

    if fever not in [0,1]:
        return False, "Fever must be 0 or 1"

    if cough not in [0,1,2]:
        return False, "Cough must be 0,1,2"

    if not (50 <= oxygen <= 100):
        return False, "Oxygen must be 50–100"

    return True, "Valid"

# ===================== FEATURE =====================
def clinical_to_text(age, fever, cough, oxygen):
    return f"Age {age}, Fever {fever}, Cough {cough}, Oxygen {oxygen}"

def get_bart_features(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = bart_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).detach().numpy()

# ===================== FUNCTIONS =====================
def upload_image():
    global selected_image_path

    file_path = filedialog.askopenfilename()
    if not file_path:
        return

    selected_image_path = file_path

    img = Image.open(file_path)
    img = img.resize((220,220))
    img = ImageTk.PhotoImage(img)

    panel.config(image=img)
    panel.image = img


def predict():
    global selected_image_path

    if selected_image_path is None:
        messagebox.showerror("Error", "Upload image first")
        return

    age = entry_age.get()
    fever = entry_fever.get()
    cough = entry_cough.get()
    oxygen = entry_oxygen.get()

    # -------- VALIDATION --------
    valid, msg = is_valid_clinical(age, fever, cough, oxygen)
    if not valid:
        messagebox.showerror("Clinical Error", msg)
        return

    # -------- IMAGE --------
    img = cv2.imread(selected_image_path)
    if img is None:
        messagebox.showerror("Error", "Invalid image file")
        return

    img = cv2.resize(img, (224,224))
    img = np.expand_dims(img, axis=0)   # ⚠️ same as training (no normalization)

    img_feat = resnet.predict(img, verbose=0)

    # -------- TEXT --------
    text = clinical_to_text(age, fever, cough, oxygen)
    bart_feat = get_bart_features(text)

    # -------- FUSION --------
    fused = np.concatenate((img_feat, bart_feat), axis=1)

    # -------- PREDICTION --------
    pred = model.predict(fused)[0]

    pred_class = np.argmax(pred)
    max_prob = np.max(pred)

    # -------- LIGHT FILTER (ONLY THIS) --------
    if max_prob < 0.55:
        messagebox.showwarning("Uncertain", "Prediction confidence is low")
        return

    # ================= RESULT =================
    result_label.config(
        text=f"{class_map[pred_class]} (Conf: {max_prob:.2f})",
        fg="green"
    )

    # ================= PIE CHART =================
    labels = [class_map[i] for i in range(len(pred))]

    fig, ax = plt.subplots(figsize=(4,4))

    explode = [0.1 if i == pred_class else 0 for i in range(len(pred))]

    ax.pie(
        pred,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        explode=explode
    )

    ax.set_title("Prediction Distribution")

    # Clear old graph
    for widget in graph_frame.winfo_children():
        widget.destroy()

    canvas = FigureCanvasTkAgg(fig, master=graph_frame)
    canvas.draw()
    canvas.get_tk_widget().pack()


# ===================== GUI =====================
root = tk.Tk()
root.title("Lung Disease Detection")
root.geometry("550x750")

panel = tk.Label(root)
panel.pack(pady=10)

tk.Button(root, text="Upload Image", command=upload_image).pack()

tk.Label(root, text="Age (1–99)").pack()
entry_age = tk.Entry(root)
entry_age.pack()

tk.Label(root, text="Fever (0/1)").pack()
entry_fever = tk.Entry(root)
entry_fever.pack()

tk.Label(root, text="Cough (0/1/2)").pack()
entry_cough = tk.Entry(root)
entry_cough.pack()

tk.Label(root, text="Oxygen (50–100)").pack()
entry_oxygen = tk.Entry(root)
entry_oxygen.pack()

tk.Button(root, text="Predict", command=predict).pack(pady=15)

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=20)

graph_frame = tk.Frame(root)
graph_frame.pack(pady=10)

root.mainloop()
