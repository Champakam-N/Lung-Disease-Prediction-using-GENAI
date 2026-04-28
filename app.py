# ===================== IMPORTS =====================
from flask import Flask, render_template, request, redirect, url_for, session
import sqlite3
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import base64
from io import BytesIO

from tensorflow.keras.models import load_model
from tensorflow.keras.applications import ResNet50

from transformers import BartTokenizer, BartModel
import torch

# ===================== APP =====================
app = Flask(__name__)
app.secret_key = "secret123"

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ===================== LOAD MODELS =====================
model = load_model("lung_multimodal_model.h5")

resnet = ResNet50(
    weights="resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5",
    include_top=False,
    pooling='avg'
)

tokenizer = BartTokenizer.from_pretrained('facebook/bart-base')
bart_model = BartModel.from_pretrained('facebook/bart-base')

class_names = ["COVID19", "NORMAL", "PNEUMONIA", "TUBERCULOSIS"]

# ===================== DATABASE =====================
def get_db():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn

def create_table():
    conn = get_db()
    conn.execute('''CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT,
                        email TEXT UNIQUE,
                        password TEXT)''')
    conn.commit()
    conn.close()

create_table()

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

    if fever not in [0, 1]:
        return False, "Fever must be 0 or 1"

    if cough not in [0, 1, 2]:
        return False, "Cough must be 0,1,2"

    if not (50 <= oxygen <= 100):
        return False, "Oxygen must be 50–100"

    return True, "Valid"

# ===================== HOME =====================
@app.route("/")
def index():
    return render_template("index.html")

# ===================== REGISTER =====================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip()
        password = request.form["password"].strip()

        conn = get_db()
        try:
            conn.execute("INSERT INTO users (name,email,password) VALUES (?,?,?)",
                         (name, email, password))
            conn.commit()
            return redirect(url_for("login"))
        except Exception as e:
            return render_template("register.html", error="Email already registered")
        finally:
            conn.close()

    return render_template("register.html")

# ===================== LOGIN =====================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip()
        password = request.form["password"].strip()
        conn = get_db()
        user = conn.execute("SELECT * FROM users WHERE email=? AND password=?",
                            (email, password)).fetchone()
        conn.close()

        if user:
            session["user"] = user["email"]
            return redirect(url_for("predict"))
        else:
            return render_template("login.html", error="Invalid email or password")

    return render_template("login.html")

# ===================== LOGOUT =====================
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))

# ===================== ABOUT =====================
@app.route("/about")
def about():
    return render_template("about.html")

# ===================== PREDICT =====================
@app.route("/predict", methods=["GET", "POST"])
def predict():

    # ===================== LOGIN PROTECTION =====================
    if "user" not in session:
        return render_template("login.html", error="Please login first")

    result = None
    confidence = None
    image_path = None
    error = None
    chart = None

    # ===================== BLOCK DIRECT ACCESS =====================
    if request.method == "GET":
        return render_template("predict.html")

    # ===================== INPUTS =====================
    file = request.files.get("image")
    age = request.form.get("age")
    fever = request.form.get("fever")
    cough = request.form.get("cough")
    oxygen = request.form.get("oxygen")

    # ===================== VALIDATION =====================
    valid, msg = is_valid_clinical(age, fever, cough, oxygen)
    if not valid:
        return render_template("predict.html", error=msg)

    if not file or file.filename == "":
        return render_template("predict.html", error="Please upload an image")

    # ===================== SAVE IMAGE =====================
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)
    image_path = filepath

    # ===================== IMAGE PROCESS =====================
    img = cv2.imread(filepath)
    if img is None:
        return render_template("predict.html", error="Invalid image file")

    img = cv2.resize(img, (224,224))
    img = np.expand_dims(img, axis=0)

    img_feat = resnet.predict(img, verbose=0)

    # ===================== TEXT FEATURE =====================
    text = f"Age {age}, Fever {fever}, Cough {cough}, Oxygen {oxygen}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = bart_model(**inputs)
    bart_feat = outputs.last_hidden_state.mean(dim=1).detach().numpy()

    # ===================== FUSION =====================
    fused = np.concatenate((img_feat, bart_feat), axis=1)

    # ===================== PREDICTION =====================
    pred = model.predict(fused)[0]
    class_index = np.argmax(pred)
    max_prob = np.max(pred)

    # ===================== LOW CONFIDENCE FILTER =====================
    if max_prob < 0.55:
        return render_template("predict.html", error="Low confidence prediction")

    result = class_names[class_index]
    confidence = round(max_prob * 100, 2)

    # ===================== CLEAN PIE CHART =====================
    labels = class_names
    values = pred

    # remove near-zero values
    filtered_labels = []
    filtered_values = []

    for l, v in zip(labels, values):
        if v > 0.02:
            filtered_labels.append(l)
            filtered_values.append(v)

    # if only one class → add dummy
    if len(filtered_values) == 1:
        filtered_labels.append("Others")
        filtered_values.append(0.001)

    colors = ['#ff4d4d', '#4da6ff', '#33cc33', '#ffcc00']

    fig, ax = plt.subplots(figsize=(5,5))

    explode = [0.08] * len(filtered_values)

    ax.pie(
        filtered_values,
        labels=filtered_labels,
        autopct='%1.1f%%',
        startangle=140,
        colors=colors[:len(filtered_values)],
        explode=explode,
        shadow=True,
        wedgeprops={'edgecolor': 'black'}
    )

    ax.set_title("Prediction Confidence Distribution", fontsize=14)

    ax.text(0, -1.2,
            f"Predicted: {result} ({confidence}%)",
            ha='center',
            fontsize=12,
            fontweight='bold')

    # ===================== SAVE CHART =====================
    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    chart = base64.b64encode(buf.getvalue()).decode()
    plt.close(fig)

    # ===================== RETURN =====================
    return render_template("predict.html",
                           result=result,
                           confidence=confidence,
                           image=image_path,
                           chart=chart)
# ===================== RUN =====================
if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)