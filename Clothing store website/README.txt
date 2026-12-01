COSC 2020 Advanced Programming fro Data Science
Assignment 3 - Milestone II: NLP Webbased Data Application (Flask)
Student number: s4215559
Student name: Delona Sebastian

How To Run (Mac, Terminal)
1. cd into this folder (s4215559) 
2. pip install -r requirements.txt (Flask, pandas, scikit-learn)
3. python app.py
4. open http://127.0.0.1:5000 in a browser (stop with Ctrl+C)
The model trains automatically when the app starts (a few seconds).

FILES
- app.py                 -> Flask application (search, item pages, review creation, recommendation model)
- templates/, static/    -> HTML templates and CSS
- assignment3_II.csv     -> Dataset with the Clothes Title or Clothes Description columns
- processed.csv          -> Milestone I Task 1 output (preprocessed review text)
- stopwords_en.txt       -> Stop word list from Milestone I (same file)
- new_review.csv        -> Created automatically, stores reviews posted on the website
- s4215559.mp4           -> Video demonstration

DESIGN NOTES
- Item                : one item = one Clothing ID (1095 items). The artificial Clothes Title or Description
                        is not unique per ID in the data, so the most frequent value for that ID is displayed.
- Search              : query and item text (title, description, class, department, division) are lower cased,
                        split into words and passed through a small stemmer, so "dress" and "dresses" give identical
                        results. All keywords must match. The page shows the number of matched items and previews.
                        Department buttons filter the results.
- Recommendation label: Milestone I's best model, GloVe averaged word embeddings + logistic regression 
                        using title + description. The review text is cleaned with the Task 1 rules
                        (tokenise, remove 1-letter words, stop words, and words not in the Task 1 vocabulary).
                        The model's label is shown with its confidence, and the reviewer can override it before confirming.
- Posted reviews appear at the top of the item page and have their own URL: /review/<id>.
- No login is implemented (not required).
-First run needs an internet connection to download the GloVe vectors