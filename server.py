import os
from flask import Flask, render_template, request

from inference import WasteClassifier


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"

classifier = WasteClassifier()


@app.route("/", methods=["GET", "POST"])
def index():
    image_url = None
    predictions = None
    error = None

    if request.method == "POST":
        if "image" not in request.files:
            error = "Không có file ảnh được gửi lên."
            return render_template("index.html", error=error)

        file = request.files["image"]

        if file.filename == "":
            error = "Bạn chưa chọn ảnh."
            return render_template("index.html", error=error)

        save_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(save_path)

        try:
            predictions = classifier.predict_image(save_path)
            image_url = save_path
        except Exception as e:
            error = f"Lỗi xử lý ảnh: {str(e)}"

    return render_template(
        "index.html",
        image_url=image_url,
        predictions=predictions,
        error=error
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)