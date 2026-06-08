from flask import Flask, render_template, request, redirect, session
import sqlite3
import numpy as np
import re
import ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
app.secret_key = "secretkey123"

# ================= DATABASE =================
conn = sqlite3.connect("users.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS users(
    username TEXT PRIMARY KEY,
    password TEXT
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS history(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT,
    question TEXT,
    answer TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()

# ================= EMBEDDING MODEL =================
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chunks = []
embeddings = None


# ================= HOME =================
@app.route("/")
def home():
    return render_template("home.html")


# ================= REGISTER =================
@app.route("/register", methods=["POST"])
def register():
    username = request.form["username"]
    password = request.form["password"]

    try:
        cursor.execute("INSERT INTO users VALUES (?,?)", (username, password))
        conn.commit()
        return redirect("/")
    except:
        return "User already exists"


# ================= LOGIN =================
@app.route("/login", methods=["POST"])
def login():
    username = request.form["username"]
    password = request.form["password"]

    cursor.execute(
        "SELECT * FROM users WHERE username=? AND password=?",
        (username, password)
    )

    if cursor.fetchone():
        session["user"] = username
        return redirect("/upload")

    return "Invalid Credentials"


# ================= UPLOAD PDF =================
@app.route("/upload", methods=["GET", "POST"])
def upload():

    global chunks, embeddings

    if "user" not in session:
        return redirect("/")

    if request.method == "POST":

        file = request.files["pdf"]
        reader = PdfReader(file)

        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""

        # chunking
        chunks = []
        for i in range(0, len(text), 400):
            chunk = text[i:i+500]
            if chunk.strip():
                chunks.append(chunk)

        embeddings = embedding_model.encode(chunks, convert_to_numpy=True)

        return redirect("/chat")

    return render_template("upload.html")


# ================= CHAT (SMART RAG) =================
@app.route("/chat", methods=["GET", "POST"])
def chat():

    global chunks, embeddings

    if "user" not in session:
        return redirect("/")

    answer = ""

    if request.method == "POST":

        if embeddings is None:
            answer = "Please upload a PDF first."
        else:

            question = request.form["question"]

            # ================= WORD LIMIT DETECTION =================
            match = re.search(r"(\d+)\s*words", question)
            word_limit = None

            if match:
                word_limit = match.group(1)

            limit_instruction = ""
            if word_limit:
                limit_instruction = f"Give answer strictly in {word_limit} words."

            # ================= EMBEDDING =================
            q_emb = embedding_model.encode(question, convert_to_numpy=True)

            def cosine_similarity(a, b):
                a = a / np.linalg.norm(a, axis=1, keepdims=True)
                b = b / np.linalg.norm(b)
                return np.dot(a, b)

            scores = cosine_similarity(embeddings, q_emb)

            top = np.argsort(scores)[-4:][::-1]

            context = "\n".join([chunks[i] for i in top])

            # ================= OLLAMA =================
            response = ollama.chat(
                model="qwen2.5:latest",
                messages=[{
                    "role": "user",
                    "content": f"""
Context:
{context}

Question:
{question}

Instruction:
{limit_instruction}

If no word limit is mentioned, give a clear and simple explanation.
"""
                }]
            )

            answer = response["message"]["content"]

            # ================= SAVE HISTORY =================
            cursor.execute("""
                INSERT INTO history(username, question, answer)
                VALUES (?,?,?)
            """, (session["user"], question, answer))

            conn.commit()

    return render_template("chat.html", answer=answer)


# ================= HISTORY =================
@app.route("/history")
def history():

    if "user" not in session:
        return redirect("/")

    cursor.execute("""
        SELECT question, answer, timestamp
        FROM history
        WHERE username=?
        ORDER BY id DESC
    """, (session["user"],))

    rows = cursor.fetchall()

    return render_template("history.html", rows=rows)


# ================= LOGOUT =================
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)