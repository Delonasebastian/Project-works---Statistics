"""
ADVANCED PROGRAMMING FOR DATA SCIENCE
ASSIGNMENT 3 -  Milestone II: NLP web-based Data Application
Student Name:  Delona Sebastian
Student ID:  s4215559

run the following command to start the application:
python app.py then open the following link in your browser: http://127.0.0.1:5000
"""

"""
References:

Pennington,J., Socher, R.,& Manning, C. D. (2014). GloVe: Global vectors for word representation. https://doi.org/10.3115/v1/D14-1162

McKinney, W. (2010). Data structures for statistical computing in Python. (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

Python Software Foundation. Datetime — Basic date and time types. In Python 3.13 documentation. https://docs.python.org/3/library/datetime.html

Pallets. Quickstart. In Flask documentation  (Version 3.1.x). https://flask.palletsprojects.com/en/stable/quickstart/

Pallets. Template designer documentation.  In Jinja documentation (Version 3.1.x). https://jinja.palletsprojects.com/en/stable/templates/

Pallets. Templates.In Flask documentation (Version 3.1.x). https://flask.palletsprojects.com/en/stable/templating/

scikit-learn developers. Feature extraction: Stop words. https://scikit-learn.org/stable/modules/feature_extraction.html#stop-words

"""


import os
from flask import Flask, render_template, request, redirect, url_for,abort,flash
import pandas as pd
import re
import datetime
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS   # Ref: (scikit-learn developers)
from sklearn.linear_model import LogisticRegression
import numpy as np
import gensim.downloader as api
from sklearn.linear_model import LogisticRegression

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE,  "assignment3_II.csv")
PROCESSED_FILE = os.path.join(BASE,  "processed.csv")
STOPWORDS_FILE =  os.path.join(BASE,  "stopwords_en.txt")
NEW_REVIEWS_FILE = os.path.join(BASE,  "new_review.csv")
PER_PAGE = 10
SEED = 42

app = Flask(__name__)
app.secret_key = 'cosc2820-assignment3' 


## 1. Text Preprocessing sames fucntions and rules as in Milestone I
TOKEN_RE =  re.compile(r"[a-zA-Z]+(?:[-'][a-zA-Z]+)?")


if os.path.exists(STOPWORDS_FILE):
   with open(STOPWORDS_FILE, 'r') as f:
         STOPWORDS = set(line.strip().lower() for line in f if line.strip())
else:
    STOPWORDS = set(ENGLISH_STOP_WORDS)
    print("Stopwords file is not found. Using default English stopwords.")


def clean_text(text,allowed_words=None):
    """
    Clean the input text by removing punctuation, converting to lowercase, and filtering out stopwords.
    If allowed_words is provided, only those words will be kept in the cleaned text.
    """
    # Convert to lowercase
    text = text.lower()
    
    # Tokenize using regex
    tokens = TOKEN_RE.findall(text)
    
    # Filter out stopwords
    if allowed_words is not None:
        tokens = [token for token in tokens if token in allowed_words]
    else:
        tokens = [token for token in tokens if token not in STOPWORDS and len(token) > 1]
    
    return ' '.join(tokens)

## 2. Load and preprocess the dataset

reviews = pd.read_csv(DATA_FILE)
processed =  pd.read_csv(PROCESSED_FILE)
processed["Review Text"] = processed['Review Text'].fillna('')
reviews["Title"] =  reviews['Title'].fillna('')
reviews["Review Text"] = reviews['Review Text'].fillna('')
N_ORIGINAL = len(reviews)
TASK1_VOCAB = set(w for t in processed["Review Text"] for w in t.split())



# 3. Recommendation model - GloVe averaged word vectors + Logistic Regression
# trained on the title + description
# Ref: (Pennington et al., 2014) - pre-trained GloVe vectors, loaded with gensim (Řehůřek & Sojka, 2010)
GLOVE = api.load("glove-wiki-gigaword-100")   # downloads on first run,cached afterwards

def embed(text):
    """Average the GloVe vectors of the words in a cleaned text."""
    vecs = [GLOVE[w] for w in text.split() if w in GLOVE]
    return np.mean(vecs, axis=0) if vecs else np.zeros(GLOVE.vector_size)

def train_model():
    both = (reviews["Title"].map(clean_text) + " " + processed["Review Text"]).str.strip()
    x = np.vstack([embed(t) for t in both])
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(x, reviews["Recommended IND"].values)
    return clf

classifier = train_model()

def predict_label(title, review_text):
    """
    Predict the label (Recommended IND) for a given title and review text.
    """
    doc =  (clean_text(title) + " " + clean_text(review_text, TASK1_VOCAB)).strip()
    p_rec = classifier.predict_proba(embed(doc).reshape(1, -1))[0][1]
    label =  int(p_rec >= 0.5)
    return label, (p_rec if label == 1 else 1 - p_rec)

# 4. Reviews created on the website
# Columns saved to new_review.csv 
NEW_COLS = ["Clothing ID", "Age", "Title", "Review Text", "Rating", "Recommended IND",
            "Positive Feedback Count", "Division Name", "Department Name", "Class Name",
            "Model Label", "Created"]

if os.path.exists(NEW_REVIEWS_FILE):
    saved = pd.read_csv(NEW_REVIEWS_FILE).fillna('')
    reviews = pd.concat([reviews, saved], ignore_index=True)


def add_review(row):
    """append one new review to memory and to the new_review.csv file"""
    global reviews
    rid = len(reviews)
    reviews = pd.concat([reviews, pd.DataFrame([row])], ignore_index=True)
    pd.DataFrame([row])[NEW_COLS].to_csv(NEW_REVIEWS_FILE, mode="a", index=False,
                                         header=not os.path.exists(NEW_REVIEWS_FILE))
    return rid

## 5. Items and Search
def simple_stem(word):
    """
    Very small stemmer so that 'dress' and 'dresses' (or 'top' and 'tops') are considered the same word."""
    if word.endswith("ies") and len(word) > 4:
        word= word[:-3] + "y"
    elif word.endswith("sses"):
        word= word[:-2]
    elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        word= word[:-1]
    if word.endswith("e") and len(word) > 4:
        word =word[:-1]
    return word

def stems(text):
    # Split text into lowercase words (2+ letters) and stem each one
    return [simple_stem(w) for w in re.findall(r"[a-z]+", str(text).lower()) if len(w) > 1]


def mode(series):
    # The most common value in a column (used to pick one title/description per item)
    return series.mode().iloc[0]


def build_items():
    """Turn the review table into a dictionary of clothing items: {Clothing ID: item info}."""
    items = {}
    for cid, g in reviews.iloc[:N_ORIGINAL].groupby("Clothing ID"):
        it = dict(cid=int(cid), title=mode(g["Clothes Title"]), desc=mode(g["Clothes Description"]),
                  cls=mode(g["Class Name"]), dept=mode(g["Department Name"]), division=mode(g["Division Name"]))
        it["title_stems"] = set(stems(it["title"]))
        it["other_stems"] = set(stems(" ".join([it["desc"], it["cls"], it["dept"], it["division"]])))
        items[int(cid)] = it
    return items


ITEMS = build_items()
DEPARTMENTS = sorted(set(i["dept"] for i in ITEMS.values()))


def item_stats():
    """review count, % recommended and average rating per item (always current, includes new reviews)"""
    # Ref: (McKinney, 2010) - pandas groupby/agg to compute review statistics per item
    g = reviews.groupby("Clothing ID").agg(n=("Rating", "size"), rec=("Recommended IND", "mean"),
                                           rating=("Rating", "mean"))
    return g.to_dict("index")


def with_stats(item, stats):
    s = stats.get(item["cid"], dict(n=0, rec=0, rating=0))
    return {**item, "n": int(s["n"]), "rec_pct": round(100 * s["rec"]), "rating": round(s["rating"], 1)}


def search_items(query, dept=""):
    q = list(dict.fromkeys(stems(query)))
    results = []
    for it in ITEMS.values():
        if dept and it["dept"] != dept:
            continue
        if not q:
            score = 1
        elif all(w in it["title_stems"] or w in it["other_stems"] for w in q):
            score = sum(3 if w in it["title_stems"] else 1 for w in q)
        else:
            continue
        results.append((score, it))
    stats = item_stats()
    out = [with_stats(it, stats) for _, it in sorted(results, key=lambda r: (-r[0], -stats.get(r[1]["cid"], {"n": 0})["n"]))]
    return out


# ----------------------------------------------------------------------------
# 6. Routes
# ----------------------------------------------------------------------------
@app.route("/")
def home():
    # directiong homepage showing 8 best matiching item
    top =search_items("")[:8]
    return render_template("index.html", top=top, departments=DEPARTMENTS)

@app.route("/search")
def search():
    #search page
    query = request.args.get("q", "").strip()
    dept = request.args.get("dept", "").strip()
    results = search_items(query, dept)
    return render_template("search.html", query=query, dept=dept, results=results, departments=DEPARTMENTS)

@app.route("/item/<int:cid>")
def item(cid):
    if cid not in ITEMS:
        abort(404)
    page =max(request.args.get("page", 1, type=int), 1)
    info= with_stats(ITEMS[cid], item_stats())
    item_reviews = reviews[reviews["Clothing ID"] == cid].sort_index(ascending=False)   
    total_pages = max((len(item_reviews) + PER_PAGE - 1) // PER_PAGE, 1)
    page = min(page, total_pages)
    chunk = item_reviews.iloc[(page - 1) * PER_PAGE: page * PER_PAGE]
    return render_template("item.html", item=info, reviews=chunk, page=page, total_pages=total_pages)


def form_values():
    # Read the 4 form fields the user typed and remove extra spaces
    return {k: request.form.get(k, "").strip() for k in ["title", "text", "rating", "age"]}


def validate(v):
    # Check the form input.
    errors = []
    if not v["title"]:
        errors.append("Please enter a review title.")
    if not v["text"]:
        errors.append("Please write your review.")
    if v["rating"] not in ["1", "2", "3", "4", "5"]:
        errors.append("Please choose a rating from 1 to 5.")
    if v["age"] and not (v["age"].isdigit() and 10 <= int(v["age"]) <= 100):
        errors.append("Age must be a number between 10 and 100 (or leave it empty).")
    return errors

 #writing a review: show the form, and when submitted show the model's suggestion.
# methods=["GET","POST"]: GET = open the empty form, POST = the user pressed "Continue".
@app.route("/item/<int:cid>/review/new", methods=["GET", "POST"])
def new_review(cid):
    if cid not in ITEMS:
        abort(404)
    info = with_stats(ITEMS[cid], item_stats())
    if request.method == "GET":
        return render_template("new_review.html", item=info, v={}, errors=[])
    v = form_values()
    errors = validate(v)
    if errors:
        return render_template("new_review.html", item=info, v=v, errors=errors)
    label, prob = predict_label(v["title"], v["text"])        # model suggestion
    return render_template("confirm_review.html", item=info, v=v, label=label, prob=round(100 * prob))

#the user confirms (possibly overriding the model), and the review is saved.
@app.route("/item/<int:cid>/review/confirm", methods=["POST"])
def confirm_review(cid):
    if cid not in ITEMS:
        abort(404)
    v = form_values()
    if validate(v) or request.form.get("recommend") not in ["0", "1"]:
        return redirect(url_for("new_review", cid=cid))
    it = ITEMS[cid]
    # Build one new row with the same columns as the other reviews
    row = {"Clothing ID": cid, "Age": int(v["age"]) if v["age"] else "", "Title": v["title"],
           "Review Text": v["text"], "Rating": int(v["rating"]),
           "Recommended IND": int(request.form["recommend"]), "Positive Feedback Count": 0,
           "Division Name": it["division"], "Department Name": it["dept"], "Class Name": it["cls"],
           "Clothes Title": it["title"], "Clothes Description": it["desc"],
           "Model Label": int(request.form.get("model_label", -1)),
           "Created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}
    rid = add_review(row)
    flash("Your review has been published.")
    return redirect(url_for("review_page", rid=rid))


@app.route("/review/<int:rid>")
def review_page(rid):
     # Page for ONE review
    if rid < 0 or rid >= len(reviews):
        abort(404)
    r = reviews.iloc[rid].to_dict()     # the review is as a dictionary
    it = with_stats(ITEMS[int(r["Clothing ID"])], item_stats())
    return render_template("review.html", r=r, rid=rid, item=it, is_new=rid >= N_ORIGINAL)

# Ref: (Python Software Foundation, n.d.-a) - datetime is used to decide whether a review is recent
def is_recent(created, hours=24):
    """True if the review was created within the last `hours` hours"""
    try:
        t = datetime.datetime.strptime(str(created), "%Y-%m-%d %H:%M")
    except ValueError:
        return False        # original reviews have no date,so they are never "recent"
    return (datetime.datetime.now() - t).total_seconds() < hours * 3600

# Ref: (Pallets, n.d.-c) - context processor makes these values available in every template
@app.context_processor
def inject_globals():
    # Anything returned here can be used in all templates without passing it every time.
    return {"n_orig": N_ORIGINAL, "is_recent": is_recent}



@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404

# Start web server only when this file is run directly (python app.py).
# debug = False so the app does not reload itself.
if __name__ == "__main__":
    app.run(debug=False, port=5000)

