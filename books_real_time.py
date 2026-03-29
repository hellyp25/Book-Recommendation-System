import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

# Set page configuration
st.set_page_config(page_title="Book Recommendation System", layout="wide")

# Title
st.title("📚 Book Recommendation System")
st.write("Discover books you'll love based on collaborative filtering!")

# ============================================================================
# 1. LOAD DATA - CHANGE YOUR FILE PATHS HERE
# ============================================================================
@st.cache_data
def load_data():
    """Load and process data - cached to avoid reloading on every interaction"""
    # CHANGE THESE PATHS: Use relative paths or upload CSVs via Streamlit
    # Option 1: Local relative paths (place CSV files in same directory as app)
    books = pd.read_csv(r"Books.csv")
    users = pd.read_csv(r"Users.csv")
    ratings = pd.read_csv(r"Ratings.csv")
    
    return books, users, ratings

# Try to load data
try:
    books, users, ratings = load_data()
    st.success("✅ Data loaded successfully!")
except FileNotFoundError:
    st.error("❌ CSV files not found! Make sure Books.csv, Users.csv, and Ratings.csv are in the same directory as this script.")
    st.stop()

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
@st.cache_data
def preprocess_data(books, users, ratings):
    """Preprocess data and build recommendation models"""
    
    # Merge ratings with book information
    ratings_with_name = ratings.merge(books, on='ISBN')
    
    # --- POPULARITY-BASED RECOMMENDATION ---
    num_rating_df = ratings_with_name.groupby('Book-Title').count()['Book-Rating'].reset_index()
    num_rating_df.rename(columns={'Book-Rating': 'num_rating'}, inplace=True)
    
    avg_rating_df = ratings_with_name.groupby('Book-Title')['Book-Rating'].mean().reset_index()
    avg_rating_df.rename(columns={'Book-Rating': 'avg_rating'}, inplace=True)
    
    popular_df = num_rating_df.merge(avg_rating_df, on="Book-Title")
    popular_df = popular_df[popular_df['num_rating'] >= 250].sort_values('avg_rating', ascending=False)
    popular_df = popular_df.merge(books, on='Book-Title').drop_duplicates('Book-Title')
    
    # --- COLLABORATIVE FILTERING ---
    # Filter users with more than 200 ratings
    literate_users = ratings_with_name.groupby('User-ID').count()['Book-Rating'] > 200
    literate_users = literate_users[literate_users].index
    
    filtered_rating = ratings_with_name[ratings_with_name['User-ID'].isin(literate_users)]
    
    # Filter books with more than 50 ratings
    famous_books = filtered_rating.groupby('Book-Title').count()['Book-Rating'] > 50
    famous_books = famous_books[famous_books].index
    
    final_rating = filtered_rating[filtered_rating['Book-Title'].isin(famous_books)]
    
    # Create pivot table
    pt = final_rating.pivot_table(index='Book-Title', columns='User-ID', values='Book-Rating')
    pt.fillna(0, inplace=True)
    
    # Calculate similarity scores
    similarity_scores = cosine_similarity(pt)
    
    return popular_df, pt, similarity_scores

popular_df, pt, similarity_scores = preprocess_data(books, users, ratings)

# ============================================================================
# 3. RECOMMENDATION FUNCTIONS
# ============================================================================
def get_popular_recommendations():
    """Get top 50 popular books"""
    return popular_df.head(50)[['Book-Title', 'Book-Author', 'Image-URL-M', 'num_rating', 'avg_rating']]

def recommend_by_book(book_name):
    """Get recommendations based on a specific book"""
    try:
        index = np.where(pt.index == book_name)[0][0]
        similar_items = sorted(
            list(enumerate(similarity_scores[index])),
            key=lambda x: x[1],
            reverse=True
        )[1:6]
        
        recommendations = []
        for i in similar_items:
            book = pt.index[i[0]]
            similarity = i[1]
            recommendations.append({'Book': book, 'Similarity Score': f'{similarity:.2f}'})
        
        return pd.DataFrame(recommendations)
    except IndexError:
        return None

# ============================================================================
# 4. STREAMLIT UI
# ============================================================================

# Create tabs for different recommendation types
tab1, tab2 = st.tabs(["Popular Books", "Get Recommendations"])

# --- TAB 1: POPULAR BOOKS ---
with tab1:
    st.subheader("🏆 Top Popular Books")
    st.write("Books with at least 250 ratings, sorted by average rating")
    
    popular_books = get_popular_recommendations()
    
    # Display books in columns
    cols = st.columns(5)
    for idx, (_, row) in enumerate(popular_books.iterrows()):
        col = cols[idx % 5]
        with col:
            try:
                st.image(row['Image-URL-M'], width=100)
            except:
                st.write("📖")
            st.write(f"**{row['Book-Title'][:30]}...**")
            st.caption(f"Author: {row['Book-Author']}")
            st.caption(f"⭐ {row['avg_rating']:.2f} ({int(row['num_rating'])} ratings)")

# --- TAB 2: COLLABORATIVE RECOMMENDATIONS ---
with tab2:
    st.subheader("💡 Book Recommendations Based on Your Selection")
    st.write("Select a book and get 5 similar book recommendations!")
    
    # Get available books for selection
    available_books = sorted(pt.index.tolist())
    
    # Select book
    selected_book = st.selectbox(
        "Choose a book:",
        available_books,
        help="Select a book to get recommendations for similar books"
    )
    
    if st.button("Get Recommendations", key="recommend_btn"):
        recommendations = recommend_by_book(selected_book)
        
        if recommendations is not None:
            st.success(f"Found {len(recommendations)} similar books!")
            
            # Display recommendations
            st.dataframe(recommendations, use_container_width=True)
            
            # Show book details for each recommendation
            st.write("---")
            st.write("**Book Details:**")
            
            for _, rec in recommendations.iterrows():
                book_title = rec['Book']
                book_data = books[books['Book-Title'] == book_title]
                
                if not book_data.empty:
                    col1, col2 = st.columns([1, 3])
                    with col1:
                        try:
                            st.image(book_data.iloc[0]['Image-URL-M'], width=100)
                        except:
                            st.write("📖")
                    with col2:
                        st.write(f"**{book_title}**")
                        st.write(f"Author: {book_data.iloc[0]['Book-Author']}")
                        st.write(f"Publisher: {book_data.iloc[0]['Publisher']}")
                        st.write(f"Year: {book_data.iloc[0]['Year-Of-Publication']}")
                        st.write(f"Similarity Score: {rec['Similarity Score']}")
                        st.write("---")
        else:
            st.error("Book not found in recommendation database!")

# ============================================================================
# 5. SIDEBAR INFO
# ============================================================================
with st.sidebar:
    st.header("📊 Dataset Statistics")
    st.metric("Total Books", len(books))
    st.metric("Total Users", len(users))
    st.metric("Total Ratings", len(ratings))
    st.metric("Popular Books (used for recommendations)", len(popular_df))
    st.write("---")
    st.write("**Note:** This system uses collaborative filtering to recommend similar books based on user ratings patterns.")