import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ── Load models ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    reg_model    = pickle.load(open('models/reg_model.pkl', 'rb'))
    clf_model    = pickle.load(open('models/clf_model.pkl', 'rb'))
    user_item    = pickle.load(open('models/user_item_matrix.pkl', 'rb'))
    user_sim_df  = pickle.load(open('models/user_sim_df.pkl', 'rb'))
    attr_name    = pickle.load(open('models/attr_name.pkl', 'rb'))
    feature_cols = pickle.load(open('models/feature_cols.pkl', 'rb'))
    return reg_model, clf_model, user_item, user_sim_df, attr_name, feature_cols

reg_model, clf_model, user_item, user_sim_df, attr_name, feature_cols = load_models()

MODE_MAP = {1: 'Business', 2: 'Couples', 3: 'Family', 4: 'Friends', 5: 'Solo'}

# ── Page config ───────────────────────────────────────────────
st.set_page_config(page_title="Tourism Analytics", page_icon="✈️", layout="wide")
st.title("Tourism Experience Analytics")
st.caption("Predict ratings, visit modes, and get personalized recommendations.")

tab1, tab2, tab3 = st.tabs(["Predict Rating", "Predict Visit Mode", "Get Recommendations"])

# ── TAB 1: Regression ─────────────────────────────────────────
with tab1:
    st.header("Predict Attraction Rating")
    st.markdown("Enter user and visit details to predict the expected rating (1–5).")

    c1, c2, c3 = st.columns(3)
    with c1:
        continent_id  = st.number_input("Continent ID (1–5)",  min_value=1, max_value=5,   value=3)
        region_id     = st.number_input("Region ID (1–21)",    min_value=1, max_value=21,  value=14)
    with c2:
        country_id    = st.number_input("Country ID (1–164)",  min_value=1, max_value=164, value=101)
        city_id       = st.number_input("City ID",             min_value=1, max_value=9143,value=3098)
    with c3:
        attr_type_id  = st.selectbox("Attraction Type ID", [2,10,13,19,34,44,45,61,63,64,72,76,82,84,91,92,93])
        visit_year    = st.selectbox("Visit Year", list(range(2013, 2023)), index=9)
        visit_month   = st.slider("Visit Month", 1, 12, 6)

    if st.button("Predict Rating", type="primary"):
        row = pd.DataFrame([[continent_id, region_id, country_id, city_id,
                              attr_type_id, visit_year, visit_month]],
                           columns=feature_cols)
        pred = reg_model.predict(row)[0]
        pred_clipped = float(np.clip(pred, 1, 5))
        st.success(f"Predicted Rating: **{pred_clipped:.2f} / 5**")

# ── TAB 2: Classification ─────────────────────────────────────
with tab2:
    st.header("Predict Visit Mode")
    st.markdown("Predict whether a user will visit as Business, Couples, Family, Friends, or Solo.")

    c1, c2, c3 = st.columns(3)
    with c1:
        continent_id2 = st.number_input("Continent ID (1–5)",  min_value=1, max_value=5,    value=3,    key='c2_cont')
        region_id2    = st.number_input("Region ID (1–21)",    min_value=1, max_value=21,   value=14,   key='c2_reg')
    with c2:
        country_id2   = st.number_input("Country ID (1–164)",  min_value=1, max_value=164,  value=101,  key='c2_cou')
        city_id2      = st.number_input("City ID",             min_value=1, max_value=9143, value=3098, key='c2_cit')
    with c3:
        attr_type_id2 = st.selectbox("Attraction Type ID", [2,10,13,19,34,44,45,61,63,64,72,76,82,84,91,92,93], key='c2_type')
        visit_year2   = st.selectbox("Visit Year", list(range(2013, 2023)), index=9, key='c2_yr')
        visit_month2  = st.slider("Visit Month", 1, 12, 6, key='c2_mo')

    if st.button("Predict Visit Mode", type="primary"):
        row = pd.DataFrame([[continent_id2, region_id2, country_id2, city_id2,
                              attr_type_id2, visit_year2, visit_month2]],
                           columns=feature_cols)
        pred_mode = clf_model.predict(row)[0]
        st.success(f"Predicted Visit Mode: **{MODE_MAP[pred_mode]}**")

# ── TAB 3: Recommendations ────────────────────────────────────
with tab3:
    st.header("Personalized Attraction Recommendations")
    st.markdown("Select a user ID to see attractions they are likely to enjoy.")

    all_users = list(user_item.index)
    selected_user = st.selectbox("Select User ID", all_users)
    top_n = st.slider("Number of Recommendations", 3, 10, 5)

    if st.button("Get Recommendations", type="primary"):
        visited_ids = set(user_item.loc[selected_user][user_item.loc[selected_user] > 0].index)
        visited_names = [attr_name.get(a, str(a)) for a in visited_ids]

        similar_users = user_sim_df[selected_user].sort_values(ascending=False).iloc[1:16].index
        scores = {}
        for sim_user in similar_users:
            sim_score = user_sim_df[selected_user][sim_user]
            for attr in user_item.columns:
                if attr not in visited_ids and user_item.loc[sim_user, attr] > 0:
                    scores[attr] = scores.get(attr, 0) + sim_score * user_item.loc[sim_user, attr]

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

        if ranked:
            st.subheader("Recommended Attractions")
            for i, (attr_id, score) in enumerate(ranked, 1):
                st.write(f"**{i}. {attr_name.get(attr_id, attr_id)}** — Score: `{score:.3f}`")
        else:
            st.info("No new recommendations — this user has already visited all attractions.")

        if visited_names:
            with st.expander("Previously Visited Attractions"):
                for v in visited_names:
                    st.write(f"- {v}")