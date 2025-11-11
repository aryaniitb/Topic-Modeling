import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Custom preprocessing function
def better_preprocessing(text):
    # Remove special characters and numbers but keep basic punctuation
    text = re.sub(r'[^a-zA-Z\s.,!?]', '', str(text))
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

# Load your data
df2_sorted = pd.read_csv(r"path to your df2_sorted.csv")

# Apply preprocessing to cleaned summaries
df2_sorted['cleaned_summary'] = df2_sorted['cleaned_summary'].apply(better_preprocessing)

# Group summaries by topic
@st.cache_data
def group_summaries(df):
    grouped = df.groupby("lda_topic")["cleaned_summary"].apply(lambda x: " ".join(x)).reset_index()
    grouped.rename(columns={"cleaned_summary": "combined_text"}, inplace=True)
    return grouped

# Streamlit app
def main():
    st.title("Session Recommendation System")
    
    query = st.text_input("Enter keywords describing your topic of interest:", "")
    
    if query:
        grouped_summaries = group_summaries(df2_sorted)
        
        # Enhanced vectorizer with better token pattern
        vectorizer = TfidfVectorizer(
            stop_words="english",
            token_pattern=r'(?u)\b[a-zA-Z]{3,}\b',  # Only words with 3+ letters
            max_features=5000
        )
        group_tfidf = vectorizer.fit_transform(grouped_summaries["combined_text"])
        
        processed_query = better_preprocessing(query)
        query_vec = vectorizer.transform([processed_query])
        
        group_sim = cosine_similarity(query_vec, group_tfidf).flatten()
        best_group_idx = group_sim.argmax()
        best_topic = grouped_summaries.loc[best_group_idx, "lda_topic"]
        
        st.subheader(f"Most Relevant Session Group: Topic {best_topic}")
        
        filtered_df = df2_sorted[df2_sorted["lda_topic"] == best_topic]
        
        # Use same vectorizer for consistency
        summary_tfidf = vectorizer.transform(filtered_df["cleaned_summary"])
        summary_sim = cosine_similarity(query_vec, summary_tfidf).flatten()
        
        # Get top 3 summaries without showing scores
        top_summaries = filtered_df.iloc[summary_sim.argsort()[-3:][::-1]]
        with st.expander("Show Top 3 Session Summaries", expanded=True):
            st.subheader("Top 3 Relevant Summaries:")
            for i, (idx, row) in enumerate(top_summaries.iterrows(), 1):
                st.markdown(f"**Summary {i}**")
                st.info(f"""
                Session ID: {row['Session_ID']}
                LDA Topic: {row['lda_topic']}
                """)
                st.write(row['Session_Summary'])
                st.write("---")
        

if __name__ == "__main__":
    main() 

# Command:- Streamlit run app.py