from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Starter catalogue: NCERT textbooks and supplementary reference books.
# Add more records as the BookBridge catalogue grows.
BOOKS = [
    # CLASS 9
    {"class": "9", "subject": "Mathematics", "title": "Mathematics Textbook for Class 9", "author": "NCERT", "type": "NCERT textbook", "keywords": "number systems polynomials coordinate geometry linear equations triangles quadrilaterals circles statistics probability"},
    {"class": "9", "subject": "Science", "title": "Science Textbook for Class 9", "author": "NCERT", "type": "NCERT textbook", "keywords": "matter atoms molecules motion force gravitation work energy sound cells tissues diversity natural resources"},
    {"class": "9", "subject": "Social Science", "title": "India and the Contemporary World I", "author": "NCERT", "type": "NCERT textbook", "keywords": "history french revolution socialism nazism"},
    {"class": "9", "subject": "Social Science", "title": "Contemporary India I", "author": "NCERT", "type": "NCERT textbook", "keywords": "geography india size location physical features drainage climate natural vegetation population"},
    {"class": "9", "subject": "Social Science", "title": "Democratic Politics I", "author": "NCERT", "type": "NCERT textbook", "keywords": "democracy constitution electoral politics institutions rights"},
    {"class": "9", "subject": "English", "title": "Beehive", "author": "NCERT", "type": "NCERT textbook", "keywords": "english prose poetry literature"},
    {"class": "9", "subject": "English", "title": "Moments", "author": "NCERT", "type": "NCERT textbook", "keywords": "english supplementary reader stories literature"},

    # CLASS 10
    {"class": "10", "subject": "Mathematics", "title": "Mathematics Textbook for Class 10", "author": "NCERT", "type": "NCERT textbook", "keywords": "real numbers polynomials pair of linear equations quadratic equations arithmetic progressions triangles trigonometry circles probability statistics"},
    {"class": "10", "subject": "Mathematics", "title": "Secondary School Mathematics for Class 10", "author": "R.S. Aggarwal", "type": "Reference book", "keywords": "maths practice problems algebra geometry trigonometry statistics"},
    {"class": "10", "subject": "Science", "title": "Science Textbook for Class 10", "author": "NCERT", "type": "NCERT textbook", "keywords": "chemical reactions acids bases metals carbon life processes electricity light heredity environment"},
    {"class": "10", "subject": "Social Science", "title": "India and the Contemporary World II", "author": "NCERT", "type": "NCERT textbook", "keywords": "history nationalism europe india global world print culture"},
    {"class": "10", "subject": "Social Science", "title": "Contemporary India II", "author": "NCERT", "type": "NCERT textbook", "keywords": "geography resources agriculture minerals manufacturing industries water"},
    {"class": "10", "subject": "Social Science", "title": "Democratic Politics II", "author": "NCERT", "type": "NCERT textbook", "keywords": "power sharing federalism democracy political parties outcomes"},
    {"class": "10", "subject": "English", "title": "First Flight", "author": "NCERT", "type": "NCERT textbook", "keywords": "english prose poetry literature"},
    {"class": "10", "subject": "English", "title": "Footprints Without Feet", "author": "NCERT", "type": "NCERT textbook", "keywords": "english supplementary reader stories literature"},

    # CLASS 11
    {"class": "11", "subject": "Accountancy", "title": "Financial Accounting Part I", "author": "NCERT", "type": "NCERT textbook", "keywords": "accountancy accounting principles accounting equation transactions journal ledger double entry system debit credit trial balance"},
    {"class": "11", "subject": "Accountancy", "title": "Financial Accounting Part II", "author": "NCERT", "type": "NCERT textbook", "keywords": "accountancy financial statements depreciation bills of exchange bank reconciliation accounting"},
    {"class": "11", "subject": "Accountancy", "title": "Accountancy for Class 11", "author": "T.S. Grewal", "type": "Reference book", "keywords": "accountancy double entry bookkeeping journal ledger debit credit accounting equation source documents trial balance"},
    {"class": "11", "subject": "Accountancy", "title": "Accountancy for Class 11", "author": "D.K. Goel", "type": "Reference book", "keywords": "accountancy double entry bookkeeping journal ledger debit credit accounting equation trial balance"},
    {"class": "11", "subject": "Business Studies", "title": "Business Studies Textbook for Class 11", "author": "NCERT", "type": "NCERT textbook", "keywords": "business trade commerce forms business organisation public private enterprises emerging modes business services social responsibility"},
    {"class": "11", "subject": "Economics", "title": "Statistics for Economics", "author": "NCERT", "type": "NCERT textbook", "keywords": "economics statistics data collection organisation presentation measures central tendency correlation index numbers"},
    {"class": "11", "subject": "Economics", "title": "Indian Economic Development", "author": "NCERT", "type": "NCERT textbook", "keywords": "indian economy development reforms liberalisation poverty human capital rural development"},
    {"class": "11", "subject": "Mathematics", "title": "Mathematics Textbook for Class 11", "author": "NCERT", "type": "NCERT textbook", "keywords": "sets relations functions trigonometry complex numbers inequalities permutations combinations binomial theorem sequences series coordinate geometry limits statistics probability"},
    {"class": "11", "subject": "Physics", "title": "Physics Part I and Part II", "author": "NCERT", "type": "NCERT textbook", "keywords": "units measurements motion laws motion work energy gravitation thermodynamics waves"},
    {"class": "11", "subject": "Chemistry", "title": "Chemistry Part I and Part II", "author": "NCERT", "type": "NCERT textbook", "keywords": "atomic structure chemical bonding thermodynamics equilibrium redox organic chemistry hydrocarbons"},
    {"class": "11", "subject": "Biology", "title": "Biology Textbook for Class 11", "author": "NCERT", "type": "NCERT textbook", "keywords": "living world biological classification plant kingdom animal kingdom cell biomolecules plant physiology human physiology"},

    # CLASS 12
    {"class": "12", "subject": "Accountancy", "title": "Accountancy Part I and Part II", "author": "NCERT", "type": "NCERT textbook", "keywords": "accountancy partnership firms company accounts shares debentures financial statements cash flow"},
    {"class": "12", "subject": "Accountancy", "title": "Accountancy for Class 12", "author": "T.S. Grewal", "type": "Reference book", "keywords": "accountancy partnership admission retirement dissolution shares debentures cash flow statements"},
    {"class": "12", "subject": "Accountancy", "title": "Accountancy for Class 12", "author": "D.K. Goel", "type": "Reference book", "keywords": "accountancy partnership company accounts shares debentures cash flow statements"},
    {"class": "12", "subject": "Business Studies", "title": "Business Studies Textbook for Class 12", "author": "NCERT", "type": "NCERT textbook", "keywords": "principles management planning organising staffing directing controlling financial management marketing consumer protection"},
    {"class": "12", "subject": "Economics", "title": "Introductory Macroeconomics", "author": "NCERT", "type": "NCERT textbook", "keywords": "national income money banking aggregate demand supply government budget balance payments"},
    {"class": "12", "subject": "Economics", "title": "Indian Economic Development", "author": "NCERT", "type": "NCERT textbook", "keywords": "indian economy development reforms employment infrastructure environment"},
    {"class": "12", "subject": "Mathematics", "title": "Mathematics Textbook for Class 12", "author": "NCERT", "type": "NCERT textbook", "keywords": "relations functions inverse trigonometry matrices determinants calculus integrals differential equations vectors three dimensional geometry probability"},
    {"class": "12", "subject": "Physics", "title": "Physics Part I and Part II", "author": "NCERT", "type": "NCERT textbook", "keywords": "electrostatics current electricity magnetism electromagnetic induction optics atoms nuclei semiconductors"},
    {"class": "12", "subject": "Chemistry", "title": "Chemistry Part I and Part II", "author": "NCERT", "type": "NCERT textbook", "keywords": "solutions electrochemistry chemical kinetics coordination compounds organic chemistry biomolecules"},
    {"class": "12", "subject": "Biology", "title": "Biology Textbook for Class 12", "author": "NCERT", "type": "NCERT textbook", "keywords": "reproduction genetics evolution human health biotechnology ecology environment"},
    {"class": "12", "subject": "History", "title": "Themes in Indian History", "author": "NCERT", "type": "NCERT textbook", "keywords": "ancient medieval modern indian history archaeology kingdoms society colonialism"},
    {"class": "12", "subject": "Political Science", "title": "Contemporary World Politics", "author": "NCERT", "type": "NCERT textbook", "keywords": "world politics cold war globalisation international organisations security"},
    {"class": "12", "subject": "Geography", "title": "Fundamentals of Human Geography", "author": "NCERT", "type": "NCERT textbook", "keywords": "human geography population migration human development resources transport communication"},
        # ARTIFICIAL INTELLIGENCE — CBSE RESOURCES

    {"class": "9", "subject": "Artificial Intelligence",
     "title": "Artificial Intelligence Curriculum and Student Resources",
     "author": "CBSE",
     "type": "CBSE curriculum resource",
     "keywords": "artificial intelligence AI project cycle data computer vision natural language processing ethics python machine learning computational thinking"},

    {"class": "10", "subject": "Artificial Intelligence",
     "title": "Artificial Intelligence Student Handbook",
     "author": "CBSE",
     "type": "CBSE curriculum resource",
     "keywords": "artificial intelligence AI project cycle modelling evaluation statistical data computer vision natural language processing python ethics"},

    {"class": "11", "subject": "Artificial Intelligence",
     "title": "Artificial Intelligence Student Handbook — Level 1",
     "author": "CBSE",
     "type": "CBSE curriculum resource",
     "keywords": "artificial intelligence AI machine learning data science neural networks python ethics project development AI assistant"},

    {"class": "12", "subject": "Artificial Intelligence",
     "title": "Artificial Intelligence Project Guide and Study Resources",
     "author": "CBSE",
     "type": "CBSE curriculum resource",
     "keywords": "artificial intelligence AI project guide project logbook machine learning python data science ethics computer vision natural language processing"}
]



def normalise_preference(value):
    """Convert the user's selection into a consistent preference label."""
    value = str(value or "Any").strip().lower()

    if "ncert" in value:
        return "ncert"
    if "reference" in value:
        return "reference"
    return "any"


def get_recommendations(class_name, subject, query, preference="Any"):
    """Filter books, score relevance and apply the selected book preference.

    The percentage is a recommendation score, not a probability or a guarantee.
    """
    matches = [
        book.copy() for book in BOOKS
        if book["class"] == class_name
        and (subject == "All subjects" or book["subject"] == subject)
    ]

    if not matches:
        return []

    preference = normalise_preference(preference)
    query = str(query or "").strip()

    # A sole available result is a complete match for the selected filters.
    if len(matches) == 1:
        matches[0]["similarity"] = 100.0
        matches[0]["match_score"] = 100.0
        return matches

    # With no text query, rank using the selected resource preference.
    if not query:
        for book in matches:
            book_type = str(book.get("type", "")).lower()
            is_ncert = "ncert" in book_type
            is_reference = "reference" in book_type

            if preference == "ncert":
                percentage = 90.0 if is_ncert else 60.0
            elif preference == "reference":
                percentage = 90.0 if is_reference else 60.0
            else:
                percentage = 80.0

            book["similarity"] = percentage
            book["match_score"] = percentage

    else:
        documents = [
            str(book.get("title", "")) + " "
            + str(book.get("author", "")) + " "
            + str(book.get("subject", "")) + " "
            + str(book.get("type", "")) + " "
            + str(book.get("keywords", ""))
            for book in matches
        ]

        try:
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2)
            )
            matrix = vectorizer.fit_transform(documents + [query])
            text_scores = cosine_similarity(
                matrix[-1], matrix[:-1]
            ).flatten()

            query_words = set(query.lower().split())

            for book, text_score in zip(matches, text_scores):
                searchable = (
                    str(book.get("title", "")) + " "
                    + str(book.get("author", "")) + " "
                    + str(book.get("subject", "")) + " "
                    + str(book.get("type", "")) + " "
                    + str(book.get("keywords", ""))
                ).lower()

                overlap = sum(
                    1 for word in query_words if word in searchable
                )
                relevance = min(1.0, float(text_score) + overlap * 0.08)

                book_type = str(book.get("type", "")).lower()
                is_ncert = "ncert" in book_type
                is_reference = "reference" in book_type

                # Preferred resource category always ranks above the other
                # category, while text relevance still affects the score.
                if preference == "ncert":
                    percentage = (
                        75.0 + relevance * 25.0
                        if is_ncert else 40.0 + relevance * 25.0
                    )
                elif preference == "reference":
                    percentage = (
                        75.0 + relevance * 25.0
                        if is_reference else 40.0 + relevance * 25.0
                    )
                else:
                    percentage = 60.0 + relevance * 40.0

                book["similarity"] = round(percentage, 1)
                book["match_score"] = percentage

        except ValueError:
            # This can happen when a query contains only stop words.
            for book in matches:
                book_type = str(book.get("type", "")).lower()
                is_ncert = "ncert" in book_type
                is_reference = "reference" in book_type

                if preference == "ncert":
                    percentage = 75.0 if is_ncert else 40.0
                elif preference == "reference":
                    percentage = 75.0 if is_reference else 40.0
                else:
                    percentage = 60.0

                book["similarity"] = percentage
                book["match_score"] = percentage

    matches.sort(
        key=lambda book: book.get("match_score", 0),
        reverse=True
    )
    return matches[:6]


def clean_filters(data):
    class_name = str(data.get("class", "11")).strip()
    subject = str(data.get("subject", "All subjects")).strip()
    query = str(data.get("query", data.get("message", ""))).strip()
    preference = normalise_preference(data.get("preference", "Any"))

    if class_name not in ["9", "10", "11", "12"]:
        class_name = "11"

    if len(query) > 200:
        query = query[:200]

    return class_name, subject, query, preference


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/recommend", methods=["POST"])
def recommend():
    data = request.get_json(silent=True) or {}
    class_name, subject, query, preference = clean_filters(data)

    books = get_recommendations(
        class_name, subject, query, preference
    )

    return jsonify({
        "class": class_name,
        "subject": subject,
        "query": query,
        "preference": preference,
        "count": len(books),
        "books": books
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    class_name, subject, query, preference = clean_filters(data)

    if not query:
        return jsonify({
            "reply": "Tell me a book title, author or topic to search."
        })

    books = get_recommendations(
        class_name, subject, query, preference
    )

    if not books:
        reply = (
            f"I couldn't find a match in the Class {class_name} "
            f"{subject} catalogue. Try another topic or choose All subjects."
        )
    else:
        reply = (
            f"I found {len(books)} matching book recommendations for "
            f"Class {class_name} {subject}. The results are ranked using "
            f"text relevance and your {preference} resource preference."
        )

    return jsonify({"reply": reply, "books": books})


if __name__ == "__main__":
    app.run(debug=True)
