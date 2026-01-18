from flask import Flask, render_template, request
import subprocess
import pandas as pd
import os

app = Flask(__name__)

# ---------------- INTRO PAGE ----------------
@app.route("/")
def intro():
    return render_template("intro.html")

# ---------------- DASHBOARD PAGE ----------------
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    output = None
    engine_id = None
    cycles = []
    health_curve = []

    if request.method == "POST":
        engine_id = request.form["engine_id"]

        # Run predict.py (UNCHANGED)
        result = subprocess.run(
            ["python", "predict.py"],
            input=f"{engine_id}\n",
            text=True,
            capture_output=True
        )

        output = result.stdout

        # Load CSV for graph
        csv_path = f"engine_{engine_id}_health_history.csv"
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            cycles = df["cycle"].tolist()
            health_curve = df["health"].tolist()

    return render_template(
        "result.html",
        output=output,
        engine_id=engine_id,
        cycles=cycles,
        health=health_curve
    )

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
