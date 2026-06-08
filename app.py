from flask import Flask, render_template, request, redirect, session
import sqlite3
import numpy as np
import ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
app.secret_key = "secretkey123"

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

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chunks = []
embeddings = None


@app.route("/", methods=["GET", "POST"])
def login():

    if request.method == "POST":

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

    return render_template("login.html")


@app.route("/register", methods=["POST"])
def register():

    username = request.form["username"]
    password = request.form["password"]

    try:
        cursor.execute(
            "INSERT INTO users VALUES (?,?)",
            (username, password)
        )

        conn.commit()
        return "Registered Successfully"

    except:
        return "User already exists"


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

        chunks = [
            text[i:i+500]
            for i in range(0, len(text), 400)
            if text[i:i+500].strip()
        ]

        embeddings = embedding_model.encode(
            chunks,
            convert_to_numpy=True
        )

        return redirect("/chat")

    return render_template("upload.html")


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

            q_emb = embedding_model.encode(
                question,
                convert_to_numpy=True
            )

            scores = np.dot(embeddings, q_emb)

            top = scores.argsort()[-5:][::-1]

            context = "\n".join(
                [chunks[i] for i in top]
            )

            response = ollama.chat(
                model="qwen2.5:latest",
                messages=[{
                    "role": "user",
                    "content": f"""
Context:
{context}

Question:
{question}
"""
                }]
            )

            answer = response["message"]["content"]

            cursor.execute(
                """
                INSERT INTO history
                (username, question, answer)
                VALUES (?,?,?)
                """,
                (
                    session["user"],
                    question,
                    answer
                )
            )

            conn.commit()

    return render_template(
        "chat.html",
        answer=answer
    )


@app.route("/history")
def history():

    if "user" not in session:
        return redirect("/")

    cursor.execute(
        """
        SELECT question, answer, timestamp
        FROM history
        WHERE username=?
        ORDER BY id DESC
        """,
        (session["user"],)
    )

    rows = cursor.fetchall()

    return render_template(
        "history.html",
        rows=rows
    )


@app.route("/logout")
def logout():

    session.clear()

    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)