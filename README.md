Book Recommendation System

Overview
This project is a basic Book Recommendation System that suggests books to users based on their ratings and preferences. It uses a simple collaborative filtering approach to find similarities between books and recommend relevant results.

Features
* Recommends books based on user ratings
* Uses similarity between books for suggestions
* Simple and easy to understand implementation
* Lightweight and suitable for demonstration purposes

Dataset
The project uses 3 main datasets:
* books.csv: Contains book details such as ISBN and book title
* ratings.csv: Contains user ratings for different books
* user.csv: Contains user information
NOTE: A reduced version of the dataset is used to keep the project lightweight and suitable for upload.

Working
* The dataset is loaded and cleaned
* A user-item matrix is created
* Similarity between books is calculated
* Based on input, similar books are recommended

How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

Limitations
* Uses a small dataset
* Basic recommendation logic
* No user authentication system


