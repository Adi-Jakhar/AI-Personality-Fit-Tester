import streamlit as st
import pickle

# ---------------- LOAD MODEL ----------------
model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Personality Fit Tester",
    page_icon="🧠",
    layout="centered"
)

# ---------------- SESSION STATE ----------------

if "page" not in st.session_state:
    st.session_state.page = 0

if "scores" not in st.session_state:
    st.session_state.scores = {}

if "show_result" not in st.session_state:
    st.session_state.show_result = False

# ---------------- QUESTIONS ----------------

categories = [
    ("Creativity", [
        "I enjoy artistic activities.",
        "I like designing or creating things.",
        "I think outside the box.",
        "I enjoy experimenting with new ideas.",
        "I prefer creative tasks over routine work."
    ]),

    ("Logic", [
        "I enjoy solving logical problems.",
        "I like coding or technical work.",
        "I analyze situations carefully.",
        "I enjoy mathematics and reasoning.",
        "I make decisions based on logic."
    ]),

    ("Communication", [
        "I enjoy speaking with people.",
        "I can explain ideas clearly.",
        "I enjoy teamwork.",
        "I feel confident presenting ideas.",
        "I like helping and guiding others."
    ]),

    ("Patience", [
        "I stay calm under pressure.",
        "I can work on tasks for long hours.",
        "I do not give up easily.",
        "I can handle repetitive work.",
        "I remain patient during challenges."
    ]),

    ("Risk Taking", [
        "I enjoy taking risks.",
        "I try new things confidently.",
        "I make bold decisions.",
        "I enjoy competitive situations.",
        "I step outside my comfort zone often."
    ])
]

# =========================================================
# RESULT PAGE
# =========================================================

if st.session_state.show_result:

    st.title("📊 Personality Analysis Summary")

    scores = st.session_state.scores

    creativity = scores["Creativity"]
    logic = scores["Logic"]
    communication = scores["Communication"]
    patience = scores["Patience"]
    risk = scores["Risk Taking"]

    # Prediction
    user_data = [[
        creativity,
        logic,
        communication,
        patience,
        risk
    ]]

    pred = model.predict(user_data)[0]

    confidence = max(model.predict_proba(user_data)[0])

    result = le.inverse_transform([pred])[0]

    st.balloons()

    st.success(f"🎯 Best Fit: {result}")

    st.info(f"Confidence Score: {round(confidence * 100, 2)}%")

    st.divider()

    # Scores
    st.subheader("📌 Your Scores")

    st.write(f"🎨 Creativity: {creativity}/10")
    st.progress(int(creativity * 10))

    st.write(f"🧠 Logic: {logic}/10")
    st.progress(int(logic * 10))

    st.write(f"🗣 Communication: {communication}/10")
    st.progress(int(communication * 10))

    st.write(f"⏳ Patience: {patience}/10")
    st.progress(int(patience * 10))

    st.write(f"⚡ Risk Taking: {risk}/10")
    st.progress(int(risk * 10))

    st.divider()

    # Career Suggestions
    st.subheader("💼 Suggested Careers")

    if result == "Creative":
        st.write("🎨 UI/UX Designer")
        st.write("🎬 Content Creator")
        st.write("🖌 Graphic Designer")
        st.write("📱 Brand Strategist")

    elif result == "Tech":
        st.write("💻 Software Developer")
        st.write("🤖 AI/ML Engineer")
        st.write("🔐 Cybersecurity Analyst")
        st.write("☁ Cloud Engineer")

    elif result == "Business":
        st.write("📈 Entrepreneur")
        st.write("📢 Marketing Manager")
        st.write("💼 Business Analyst")
        st.write("🤝 Sales Strategist")

    elif result == "Hybrid":
        st.write("🚀 Startup Founder")
        st.write("📊 Product Manager")
        st.write("🧩 Innovation Consultant")
        st.write("🌐 Tech Entrepreneur")

    st.divider()

    # Restart Button
    if st.button("🔄 Restart Test"):

        for key in list(st.session_state.keys()):
            del st.session_state[key]

        st.rerun()

# =========================================================
# QUESTION PAGES
# =========================================================

else:

    st.title("🧠 AI Personality Fit Tester")

    category_name, questions = categories[st.session_state.page]

    st.subheader(f"📌 {category_name}")

    st.write(
        f"Page {st.session_state.page + 1} of {len(categories)}"
    )

    st.divider()

    answers = []

    for i, q in enumerate(questions):

        st.write(f"### {i+1}. {q}")

        question_key = f"{category_name}_{i}"

        # Default answer
        if question_key not in st.session_state:
            st.session_state[question_key] = 3

        options = [1, 2, 3, 4, 5]

        answer = st.radio(
            "Choose:",
            options,
            horizontal=True,
            index=options.index(st.session_state[question_key]),
            key=f"radio_{question_key}"
        )

        # SAVE ANSWER
        st.session_state[question_key] = answer

        answers.append(answer)

        st.divider()

    # ---------------- BUTTONS ----------------

    col1, col2 = st.columns(2)

    # BACK BUTTON
    with col1:

        if st.session_state.page > 0:

            if st.button("⬅ Back"):

                st.session_state.page -= 1

                st.rerun()

    # NEXT / FINISH BUTTON
    with col2:

        # Save current category score
        total = sum(answers)

        final_score = round((total / 25) * 10, 2)

        st.session_state.scores[category_name] = final_score

        # NEXT
        if st.session_state.page < len(categories) - 1:

            if st.button("Next ➡"):

                st.session_state.page += 1

                st.rerun()

        # FINISH
        else:

            if st.button("🚀 Finish Test"):

                st.session_state.show_result = True

                st.rerun()