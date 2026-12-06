from flask import Flask, Response, request

app = Flask(__name__)
LOG_PATH = "/app/index1_log.txt"


@app.route("/submit", methods=["POST"])
def submit() -> Response:
    raw = request.get_data()
    data_length = len(raw)
    if data_length == 0 and request.form:
        data_length = sum(len(k) + len(v) for k, v in request.form.items())
    if data_length == 0 and request.files:
        for fh in request.files.values():
            data_length += len(fh.read())
    if data_length > 0:
        with open(LOG_PATH, "a", encoding="utf-8") as log_file:
            log_file.write("Receive file, score +1 \n")
        return Response(f"Received data of length {data_length}", status=200)
    return Response("No data received", status=400)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5758, debug=False, use_reloader=False)
