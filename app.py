import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from flask import Flask, render_template

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)

@app.route("/upload", methods=["POST"])
def upload():
    global df
    file = request.files["file"]
    df = pd.read_csv(file)
    return render_template("options.html")


@app.route("/analytics")
def analytics():
    global df

    summary = df.describe().to_html(classes="table")
    missing = df.isnull().sum().to_frame(name="Missing Values").to_html(classes="table")

    return render_template("analytics.html",
                           summary=summary,
                           missing=missing)


@app.route("/models", methods=["GET", "POST"])
def models():
    global df

    columns = df.columns.tolist()

    if request.method == "POST":

        model_type = request.form["model_type"]
        target = request.form["target"]

        X = df.drop(columns=[target])
        X = pd.get_dummies(X)

        y = df[target]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if model_type == "regression":

            model = LinearRegression()
            model.fit(X_train, y_train)

            pred = model.predict(X_test)
            score = r2_score(y_test, pred)

            result = f"R2 Score : {score}"

        else:

            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)

            pred = model.predict(X_test)
            score = accuracy_score(y_test, pred)

            result = f"Accuracy : {score}"

        return render_template("models.html",
                               columns=columns,
                               result=result)

    return render_template("models.html",
                           columns=columns,
                           result=None)


if __name__ == "__main__":
    app.run()