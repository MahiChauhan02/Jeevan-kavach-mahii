import csv, io, os, random, sqlite3
from datetime import datetime, date, timedelta
from pathlib import Path
import numpy as np
from flask import Flask, render_template, request, jsonify, Response
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
DB_PATH = Path(__file__).resolve().parent / "jeevan_kavach_ml.db"


def get_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def q(sql, args=()):
    with get_db() as con:
        return [dict(r) for r in con.execute(sql, args).fetchall()]


def init_db():
    with get_db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS medicines(
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            dose TEXT DEFAULT '', schedule TEXT NOT NULL, frequency TEXT DEFAULT 'Daily',
            stock INTEGER DEFAULT 0, expiry TEXT DEFAULT '', notes TEXT DEFAULT '',
            created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS dose_logs(
            id INTEGER PRIMARY KEY AUTOINCREMENT, medicine_id INTEGER,
            medicine_name TEXT NOT NULL, scheduled_date TEXT NOT NULL,
            scheduled_time TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('Taken','Missed')),
            logged_at TEXT NOT NULL,
            FOREIGN KEY(medicine_id) REFERENCES medicines(id) ON DELETE SET NULL);
        CREATE TABLE IF NOT EXISTS alerts(
            id INTEGER PRIMARY KEY AUTOINCREMENT, message TEXT NOT NULL,
            created_at TEXT NOT NULL, acknowledged INTEGER DEFAULT 0);
        """)


def expiry_status(expiry):
    """Rule-based expiry classification: Safe / Expiring soon / Expired."""
    if not expiry:
        return "none", "No date", None
    days = (date.fromisoformat(expiry) - date.today()).days
    if days < 0:
        return "exp", "Expired", days
    if days <= 60:
        return "soon", "Expiring soon", days
    return "safe", "Safe", days


# ---------------------------------------------------------------- CRUD API
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/medicines", methods=["GET", "POST"])
def medicines_api():
    if request.method == "POST":
        d = request.get_json(force=True)
        name, sched = (d.get("name") or "").strip(), (d.get("schedule") or "").strip()
        if not name or not sched:
            return jsonify(error="Name and reminder time are required"), 400
        try:
            stock = max(0, int(d.get("stock") or 0))
        except ValueError:
            stock = 0
        with get_db() as con:
            con.execute("""INSERT INTO medicines(name,dose,schedule,frequency,stock,expiry,notes,created_at)
                VALUES(?,?,?,?,?,?,?,?)""",
                        (name, (d.get("dose") or "").strip(), sched, d.get("frequency") or "Daily", stock,
                         d.get("expiry") or "", (d.get("notes") or "").strip(),
                         datetime.now().isoformat(timespec="seconds")))
        return jsonify(ok=True)
    today = date.today().isoformat()
    meds = q("SELECT * FROM medicines ORDER BY schedule,name")
    done = {r["medicine_id"]: r["status"] for r in
            q("SELECT medicine_id,status FROM dose_logs WHERE scheduled_date=?", (today,))}
    for m in meds:
        m["exp_class"], m["exp_label"], m["exp_days"] = expiry_status(m["expiry"])
        m["today"] = done.get(m["id"], "Pending")
    return jsonify(meds)


@app.route("/api/medicines/<int:mid>", methods=["DELETE"])
def delete_medicine(mid):
    with get_db() as con:
        con.execute("DELETE FROM medicines WHERE id=?", (mid,))
    return jsonify(ok=True)


@app.route("/api/dose/<int:mid>/<status>", methods=["POST"])
def mark_dose(mid, status):
    if status not in ("Taken", "Missed"):
        return jsonify(error="Invalid status"), 400
    meds = q("SELECT * FROM medicines WHERE id=?", (mid,))
    if not meds:
        return jsonify(error="Medicine not found"), 404
    m, now, today = meds[0], datetime.now().isoformat(timespec="seconds"), date.today().isoformat()
    with get_db() as con:
        ex = con.execute("""SELECT id,status FROM dose_logs WHERE medicine_id=? AND scheduled_date=?
            AND scheduled_time=? ORDER BY id DESC LIMIT 1""", (mid, today, m["schedule"])).fetchone()
        if ex:
            con.execute("UPDATE dose_logs SET status=?,logged_at=? WHERE id=?", (status, now, ex["id"]))
            if ex["status"] != "Taken" and status == "Taken":
                con.execute("UPDATE medicines SET stock=MAX(stock-1,0) WHERE id=?", (mid,))
            if ex["status"] == "Taken" and status == "Missed":
                con.execute("UPDATE medicines SET stock=stock+1 WHERE id=?", (mid,))
        else:
            con.execute("""INSERT INTO dose_logs(medicine_id,medicine_name,scheduled_date,scheduled_time,status,logged_at)
                VALUES(?,?,?,?,?,?)""", (mid, m["name"], today, m["schedule"], status, now))
            if status == "Taken":
                con.execute("UPDATE medicines SET stock=MAX(stock-1,0) WHERE id=?", (mid,))
        if status == "Missed":
            con.execute("INSERT INTO alerts(message,created_at) VALUES(?,?)",
                        (f"Missed dose recorded for {m['name']}. Review the routine.", now))
    return jsonify(ok=True)


@app.route("/api/summary")
def summary():
    logs = q("SELECT status FROM dose_logs")
    taken = sum(l["status"] == "Taken" for l in logs)
    meds = q("SELECT * FROM medicines")
    cls = [expiry_status(m["expiry"])[0] for m in meds]
    return jsonify(total=len(meds), safe=cls.count("safe") + cls.count("none"), soon=cls.count("soon"),
                   expired=cls.count("exp"), low_stock=sum(m["stock"] <= 3 for m in meds),
                   adherence=round(taken * 100 / len(logs), 1) if logs else 0, logs=len(logs),
                   alerts=q("SELECT * FROM alerts WHERE acknowledged=0 ORDER BY created_at DESC LIMIT 5"))


@app.route("/api/alerts/<int:aid>/ack", methods=["POST"])
def ack(aid):
    with get_db() as con:
        con.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (aid,))
    return jsonify(ok=True)


@app.route("/api/history")
def history():
    st = request.args.get("status", "All")
    if st in ("Taken", "Missed"):
        return jsonify(q("SELECT * FROM dose_logs WHERE status=? ORDER BY logged_at DESC LIMIT 200", (st,)))
    return jsonify(q("SELECT * FROM dose_logs ORDER BY logged_at DESC LIMIT 200"))


@app.route("/export.csv")
def export_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Medicine", "Scheduled date", "Scheduled time", "Status", "Logged at"])
    for r in q("SELECT medicine_name,scheduled_date,scheduled_time,status,logged_at FROM dose_logs ORDER BY logged_at DESC"):
        w.writerow(list(r.values()))
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=jeevan_kavach_dose_history.csv"})


@app.route("/api/seed", methods=["POST"])
def seed():
    """Generates 60 days of SYNTHETIC demo history so the ML models have data to learn from."""
    today = date.today()
    demo = [("Metformin", "500mg", "08:00", 120, 300, 0.05), ("Amlodipine", "5mg", "09:30", 60, 25, 0.08),
            ("Atorvastatin", "10mg", "21:30", 40, -10, 0.30), ("Vitamin D3", "60000IU", "13:00", 3, 150, 0.45),
            ("Ibuprofen", "200mg", "23:00", 2, 40, 0.55)]
    random.seed(7)
    with get_db() as con:
        if con.execute("SELECT COUNT(*) FROM medicines").fetchone()[0] == 0:
            for n, d, t, s, e, _ in demo:
                con.execute("INSERT INTO medicines(name,dose,schedule,stock,expiry,created_at) VALUES(?,?,?,?,?,?)",
                            (n, d, t, s, (today + timedelta(days=e)).isoformat(), datetime.now().isoformat()))
        bias = {d[0]: d[5] for d in demo}
        con.execute("DELETE FROM dose_logs")
        for m in con.execute("SELECT * FROM medicines").fetchall():
            hour = int(m["schedule"][:2])
            for k in range(60, 0, -1):
                day = today - timedelta(days=k)
                p = 0.05 + bias.get(m["name"], 0.15) + (0.25 if hour >= 21 else 0) \
                    + (0.12 if day.weekday() >= 5 else 0) - 0.03 * (k < 20)
                st = "Missed" if random.random() < p else "Taken"
                con.execute("""INSERT INTO dose_logs(medicine_id,medicine_name,scheduled_date,scheduled_time,status,logged_at)
                    VALUES(?,?,?,?,?,?)""", (m["id"], m["name"], day.isoformat(), m["schedule"], st,
                                             f"{day.isoformat()}T{m['schedule']}:00"))
    return jsonify(ok=True)


# ---------------------------------------------------------------- MACHINE LEARNING
def feats(hour, weekday, miss_rate):
    return [hour, weekday, int(weekday >= 5), miss_rate]


def build_dataset(logs):
    """One row per dose: hour, weekday, weekend flag, medicine's miss-rate over its previous 7 doses."""
    X, y, hist = [], [], {}
    for l in sorted(logs, key=lambda r: (r["scheduled_date"], r["scheduled_time"])):
        h = hist.setdefault(l["medicine_name"], [])
        prev = h[-7:]
        rate = sum(prev) / len(prev) if prev else 0.0
        X.append(feats(int(l["scheduled_time"][:2]), date.fromisoformat(l["scheduled_date"]).weekday(), rate))
        miss = int(l["status"] == "Missed")
        y.append(miss)
        h.append(miss)
    return np.array(X), np.array(y), hist


@app.route("/api/ml/classification")
def ml_classification():
    """CLASSIFICATION: Random Forest predicts the probability that today's dose will be MISSED."""
    logs = q("SELECT * FROM dose_logs")
    X, y, hist = build_dataset(logs) if logs else (np.array([]), np.array([]), {})
    if len(y) < 30 or min(np.bincount(y, minlength=2)) < 3:
        return jsonify(ready=False, message="Need at least 30 dose logs with both Taken and Missed. Load demo data or keep logging.")
    clf = RandomForestClassifier(n_estimators=120, max_depth=5, class_weight="balanced", random_state=42)
    cv = min(5, int(min(np.bincount(y))))
    acc = float(cross_val_score(clf, X, y, cv=cv, scoring="accuracy").mean())
    clf.fit(X, y)
    risks = []
    for m in q("SELECT * FROM medicines"):
        prev = hist.get(m["name"], [])[-7:]
        rate = sum(prev) / len(prev) if prev else 0.0
        p = float(clf.predict_proba([feats(int(m["schedule"][:2]), date.today().weekday(), rate)])[0][1])
        risks.append(dict(name=m["name"], time=m["schedule"], risk=round(p * 100, 1),
                          level="High" if p >= .5 else "Medium" if p >= .25 else "Low"))
    risks.sort(key=lambda r: -r["risk"])
    names = ["Hour of day", "Weekday", "Weekend", "Recent miss rate"]
    imp = sorted(zip(names, clf.feature_importances_.round(3).tolist()), key=lambda t: -t[1])
    return jsonify(ready=True, model="Random Forest Classifier", accuracy=round(acc * 100, 1),
                   samples=len(y), risks=risks, importance=[dict(feature=a, value=b) for a, b in imp])


@app.route("/api/ml/regression")
def ml_regression():
    """REGRESSION: (1) Linear Regression forecasts daily adherence; (2) stock run-out days per medicine."""
    daily = {}
    for l in q("SELECT scheduled_date d,status s FROM dose_logs"):
        t = daily.setdefault(l["d"], [0, 0])
        t[0] += l["s"] == "Taken"
        t[1] += 1
    days = sorted(daily)[-30:]
    if len(days) < 7:
        return jsonify(ready=False, message="Need at least 7 days of dose history.")
    y = np.array([daily[d][0] * 100 / daily[d][1] for d in days])
    X = np.arange(len(days)).reshape(-1, 1)
    lr = LinearRegression().fit(X, y)
    fut = np.arange(len(days), len(days) + 7).reshape(-1, 1)
    pred = np.clip(lr.predict(fut), 0, 100)
    last = date.fromisoformat(days[-1])
    stock = []
    for m in q("SELECT * FROM medicines"):
        taken = q("""SELECT COUNT(*) c FROM dose_logs WHERE medicine_id=? AND status='Taken'
                     AND scheduled_date>=?""", (m["id"], (date.today() - timedelta(days=30)).isoformat()))[0]["c"]
        rate = taken / 30 if taken else 1.0
        left = round(m["stock"] / rate, 1)
        stock.append(dict(name=m["name"], stock=m["stock"], per_day=round(rate, 2), days_left=left,
                          refill_by=(date.today() + timedelta(days=int(left))).isoformat()))
    stock.sort(key=lambda s: s["days_left"])
    return jsonify(ready=True, model="Linear Regression", r2=round(float(lr.score(X, y)), 3),
                   slope=round(float(lr.coef_[0]), 3), labels=days + [(last + timedelta(days=i + 1)).isoformat() for i in range(7)],
                   actual=[round(v, 1) for v in y], forecast=[round(float(v), 1) for v in pred], stock=stock)


@app.route("/api/ml/clustering")
def ml_clustering():
    """CLUSTERING: K-Means groups medicines by adherence, miss count, schedule hour and stock level."""
    rows = []
    for m in q("SELECT * FROM medicines"):
        lg = q("SELECT status FROM dose_logs WHERE medicine_id=?", (m["id"],))
        if len(lg) >= 5:
            tk = sum(l["status"] == "Taken" for l in lg)
            rows.append(dict(name=m["name"], adherence=round(tk * 100 / len(lg), 1), missed=len(lg) - tk,
                             hour=int(m["schedule"][:2]) + int(m["schedule"][3:5]) / 60, stock=m["stock"]))
    if len(rows) < 3:
        return jsonify(ready=False, message="Need at least 3 medicines with 5+ logs each.")
    X = StandardScaler().fit_transform([[r["adherence"], r["missed"], r["hour"], r["stock"]] for r in rows])
    k = min(3, len(rows) - 1)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    sil = float(silhouette_score(X, km.labels_)) if len(set(km.labels_)) > 1 else 0
    order = sorted(set(km.labels_), key=lambda c: -np.mean([r["adherence"] for r, l in zip(rows, km.labels_) if l == c]))
    names = ["Reliable", "Moderate", "Needs attention"] if k == 3 else ["Reliable", "Needs attention"]
    cmap = {c: names[i] for i, c in enumerate(order)}
    for r, l in zip(rows, km.labels_):
        r["cluster"] = cmap[l]
    return jsonify(ready=True, model=f"K-Means (k={k})", silhouette=round(sil, 3), points=rows)


init_db()
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.environ.get("PORT", 5001)))
