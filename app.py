from flask import Flask, render_template, request, redirect, url_for
from transformers import pipeline
import sqlite3
from datetime import datetime

app = Flask(__name__)

# Load AI sentiment analysis model
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

# Database connection
def get_db_connection():
    conn = sqlite3.connect("sentiment.db")
    conn.row_factory = sqlite3.Row
    return conn


# Create database table
def create_table():
    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


create_table()


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None
    text = ""

    if request.method == "POST":
        text = request.form["text"].strip()

        if text:
            prediction = sentiment_analyzer(text)[0]

            result = prediction["label"]
            confidence = round(prediction["score"] * 100, 2)

            # Save analysis to database
            conn = get_db_connection()

            conn.execute(
                """
                INSERT INTO history
                (text, sentiment, confidence, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    text,
                    result,
                    confidence,
                    datetime.now().strftime("%d-%m-%Y %H:%M:%S")
                )
            )

            conn.commit()
            conn.close()

    # Get recent analysis history
    conn = get_db_connection()

    history = conn.execute(
        "SELECT * FROM history ORDER BY id DESC LIMIT 10"
    ).fetchall()

    conn.close()

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        text=text,
        history=history
    )


@app.route("/clear-history", methods=["POST"])
def clear_history():
    conn = get_db_connection()

    conn.execute("DELETE FROM history")

    conn.commit()
    conn.close()

    return redirect(url_for("home"))


if __name__ == "__main__":
    app.run(debug=True)