import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import plotly.express as px
from streamlit_plotly_events import plotly_events

# ----- Preprocessing Function -----
def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', str(text))
    return text.lower()

# ----- Load Data -----
df2_sorted = pd.read_csv(r"Path to your file\df2_sorted.csv")
df2_sorted['cleaned_summary'] = df2_sorted['cleaned_summary'].apply(clean_text)
df2_sorted['keyword_count'] = df2_sorted['cleaned_summary'].apply(lambda x: len(x.split()))

# ----- Global TF-IDF Computation -----
global_tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
global_matrix = global_tfidf.fit_transform(df2_sorted['cleaned_summary'])

# ----- Dimensionality Reduction (PCA) -----
pca = PCA(n_components=2)
coords = pca.fit_transform(global_matrix.toarray())
df2_sorted['x'] = coords[:, 0]
df2_sorted['y'] = coords[:, 1]

# Scale bubble size
df2_sorted['size'] = np.sqrt(df2_sorted['keyword_count']) * 10

# ----- Session Bubble Chart -----
def plot_session_bubbles():
    fig = px.scatter(
        df2_sorted,
        x='x', y='y', size='size',
        hover_data=['Session_Summary', 'keyword_count', 'lda_topic'],
        color='lda_topic',
        title='Session Visualization (Each bubble is a session)',
        size_max=40, labels={'lda_topic': 'LDA Topic'}
    )
    fig.update_layout(hovermode='closest', plot_bgcolor='white', height=600)
    return fig

# ----- Word Cloud Function -----
def generate_wordcloud(text, session_id, use_tfidf=False):
    if use_tfidf:
        # Extract TF-IDF weights for this session only
        session_index = df2_sorted[df2_sorted['Session_ID'] == session_id].index[0]
        tfidf_vector = global_matrix[session_index].toarray().flatten()
        words = global_tfidf.get_feature_names_out()
        weights = {word: tfidf_vector[i] for i, word in enumerate(words) if tfidf_vector[i] > 0}
    else:
        # Simple word frequency for local importance
        words = text.split()
        weights = pd.Series(words).value_counts().to_dict()

    wc = WordCloud(width=800, height=400, background_color='white').generate_from_frequencies(weights)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    return fig

# ----- Streamlit App -----
def main():
    st.title("Interactive Session Explorer")
    
    # Display session bubbles
    st.header("Session Visualization")
    fig = plot_session_bubbles()
    st.plotly_chart(fig, use_container_width=True)

    # Capture selection
    selected_points = plotly_events(fig, click_event=True)

    if selected_points:
        selected_idx = selected_points[0]['pointIndex']
        session = df2_sorted.iloc[selected_idx]

        st.subheader(f"Analysis for Selected Session")
        st.markdown(f"**Session ID:** {session['Session_ID']} | **LDA Topic:** {session['lda_topic']}")
        st.markdown("**Original Session Summary:**")
        st.write(session['Session_Summary'])

        # Word clouds
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Local Word Cloud (Within Session)**")
            st.pyplot(generate_wordcloud(session['cleaned_summary'], use_tfidf=False))

        with col2:
            st.markdown("**Global Word Cloud (Across All Sessions)**")
            st.pyplot(generate_wordcloud(session['cleaned_summary'], use_tfidf=True))

if __name__ == '__main__':
    main()

# Command:- Streamlit run app2.py