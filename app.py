
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Sample BookBridge catalogue
BOOKS = [
    {
        "title": "NCERT Mathematics Class 11",
        "subject": "Mathematics",
        "class": "11",
        "board": "CBSE",
        "description": "NCERT textbook covering sets, relations, functions, algebra, trigonometry, coordinate geometry and statistics."
    },
    {
        "title": "Mathematics Exemplar Class 11",
        "subject": "Mathematics",
        "class": "11",
        "board": "CBSE",
        "description": "Advanced mathematics practice questions, problem solving, algebra, calculus foundations and examination preparation."
    },
    {
        "title": "NCERT Physics Class 11",
        "subject": "Physics",
        "class": "11",
        "board": "CBSE",
        "description": "Physics textbook covering mechanics, motion, force, energy, thermodynamics and waves."
    },
    {
        "title": "NCERT Chemistry Class 11",
        "subject": "Chemistry",
        "class": "11",
        "board": "CBSE",
        "description": "Chemistry textbook covering atomic structure, chemical bonding, periodic table, organic chemistry and reactions."
    },
    {
        "title": "English Hornbill Class 11",
        "subject": "English",
        "class": "11",
        "board": "CBSE",
        "description": "English literature textbook containing prose, poetry, reading comprehension and language learning."
    },
    {
        "title": "NCERT Biology Class 11",
        "subject": "Biology",
        "class": "11",
        "board": "CBSE",
        "description": "Biology textbook covering living organisms, plant physiology, human physiology, cells and biodiversity."
    },
    {
        "title": "NCERT Mathematics Class 10",
        "subject": "Mathematics",
        "class": "10",
        "board": "CBSE",
        "description": "Mathematics textbook covering algebra, geometry, trigonometry, statistics and probability."
    },
    {
        "title": "Mathematics Practice Workbook Class 12",
        "subject": "Mathematics",
        "class": "12",
        "board": "CBSE",
        "description": "Mathematics exercises covering calculus, matrices, probability, vectors and advanced algebra."
    }
]

# Prepare text for the machine-learning model
book_texts = [
    (
        book["title"] + " " +
        book["subject"] + " " +
        book["class"] + " " +
        book["board"] + " " +
        book["description"]
    )
    for book in BOOKS
]

# Train the TF-IDF representation on our catalogue
vectorizer = TfidfVectorizer(stop_words="english")
book_vectors = vectorizer.fit_transform(book_texts)


@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    search_query = ""
    message = ""

    if request.method == "POST":
        search_query = request.form.get("query", "").strip()

        if not search_query:
            message = "Please enter what learning material you need."
        else:
            # Convert the student's request into a vector
            query_vector = vectorizer.transform([search_query])

            # Compare the request with every book
            scores = cosine_similarity(
                query_vector, book_vectors
            ).flatten()

            # Rank the books by similarity
            ranked_indices = scores.argsort()[::-1][:3]

            for index in ranked_indices:
                score = float(scores[index])

                if score > 0:
                    recommendations.append({
                        **BOOKS[index],
                        "similarity": round(score * 100, 1)
                    })

            if not recommendations:
                message = (
                    "No close match was found. "
                    "Try including the subject, class or topic."
                )

    return render_template(
        "index.html",
        recommendations=recommendations,
        search_query=search_query,
        message=message
    )


if __name__ == "__main__":
    app.run(debug=True)
