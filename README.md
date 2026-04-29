# 🎬 Hybrid Movie & TV Show Recommender System (Netflix Dataset)

A content-based recommendation system that compares different NLP approaches for measuring similarity between movies and TV shows using textual metadata.
The project implements a benchmark pipeline with TF-IDF, Word2Vec, BERT embeddings, and a hybrid model to analyze how different text representations affect recommendation quality.

---

## 📌 Problem Statement

The goal of this project is to build a recommendation system that suggests similar movies and TV shows based on textual metadata such as:
- Title
- Description
- Cast
- Genre
- Director

This is a **content-based recommendation system**, meaning it does not rely on user interaction data.

---
##  🧠 Project Idea

Instead of relying on a single embedding technique, this project evaluates multiple NLP approaches and compares their performance on the same dataset.   

It focuses not only on building a recommender system but also on understanding the strengths and limitations of different text representations.

---
## ⚙️ Approach
This project implements and compares **four different models**:

### 🔹 TF-IDF (Lexical Baseline)
- Captures keyword-based similarity
- Fast and interpretable
- Strong for exact word overlap
- Limited semantic understanding

### 🔹 Word2Vec (Word-Level Semantics)
* Learns vector representations for individual words
* Captures semantic relationships between words
* Produces embeddings at word level only   

⚠️ Limitation:
Word2Vec shows weak performance on short movie descriptions due to:
- lack of sentence-level context
- averaging of word vectors
- high lexical repetition across documents

As a result, it produces less discriminative document representations.
### 🔹 BERT (Sentence-Level Semantics)
- Generates sentence-level embeddings
- Context-aware representation of full descriptions
- Captures deep semantic meaning beyond keywords

Provides the most stable and meaningful similarity structure among all models.

### 🔹 Hybrid model
Combines:
- TF-IDF (lexical signal)
- Word2Vec (word-level semantics)
- BERT (contextual semantics)

This approach balances precision and semantic generalization.

---
## 🔬 Model Comparison
Example query: **"House Party"**

- **TF-IDF** → keyword-based similarity (strong lexical overlap)
- **Word2Vec** → unstable semantic similarity
- **BERT** → strong contextual grouping
- **Hybrid** → best balance between relevance and diversity

---
## 🏗️ Pipeline
1. Data loading and preprocessing   
2. Text cleaning and tokenization
3. Feature extraction:   
 * TF-IDF vectors   
 * Word2Vec embeddings   
 * BERT embeddings    
4. Similarity computation (cosine similarity)
5. Recommendation generation
6. Model comparison
---

##  🛠️ Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Gensim  
- Sentence Transformers  
- SciPy  
- Matplotlib / Seaborn  

---

## 📁 Project Structure

```text
netflix-recommender/
│
├── artifacts/
│   └── bert_vectors.npy
│   └── df_clean.csv
│   └── tfidf_matrix.npz
│   └── tfidf_vectorizer.pkl
│   └── w2v_vectors.npy
│   └── word2vec.model
├── data/
│   └── netflix_titles.csv
├── notebooks/
│   └── demo_recommender.ipynb
│   └── eda_recommender.ipynb
├── src/
│   ├── bert_features.py
│   ├── data_preprocessing.py
│   ├── features.py
│   ├── hybrid_model.py
│   └── recommender.py
│
├── config.py
├── main.py
└── README.md
├── requirements.txt
```
---
## 📎 Dataset

Dataset from Kaggle:
https://www.kaggle.com/datasets/shivamb/netflix-shows   
Place:
data/netflix_titles.csv
---
## ▶️ How to run

```bash

pip install -r requirements.txt
python main.py
```

###  Example usage
```bash
recommender.recommend("House Party")
```

### Demo
```
Input: "House Party"
============================ TF-IDF ========================
                                             title   score
                                     House Party 2  0.452926
                                          Superbad  0.402744
                                        The Cruise  0.400846
  Trailer Park Boys: Say Goodnight to the Bad Guys  0.385638
                                     Trainspotting  0.382990
                   Beavis and Butt-head Do America  0.382979
                 Harold & Kumar Go to White Castle  0.382979
                    Jay and Silent Bob Strike Back  0.382979
                     Cheech & Chong's Still Smokin  0.382979
    The Naked Gun: From the Files of Police Squad!  0.382979
    
=========================== Word2Vec =======================
                                             title   score
                      A New York Christmas Wedding  0.997463
                     Little Singham: Kaal Ka Badla  0.996933
                                        Koi Aap Sa  0.996743
                                     She's the One  0.996058
 InuYasha the Movie 2: The Castle Beyond the Lo...  0.996034
 InuYasha: The Movie 2: The Castle Beyond the L...  0.996034
                                            ICarly  0.996011
                                 Barbie: Spy Squad  0.995600
                              What Keeps You Alive  0.995523
                                     Bo on the Go!  0.995474
                                     
============================= BERT =========================
                                             title   score
                                 It Comes at Night  0.608943
                           You're Everything To Me  0.540908
                                           Dear Ex  0.536003
                                           Fanatyk  0.535699
                                     Gimme Shelter  0.533201
                                            Marlon  0.531239
                                          Kasanova  0.529273
                                           Brother  0.521784
                                  Little Big Women  0.521160
                             Any Crybabies Around?  0.514224
                             
============================ HYBRID =========================
                                             title   score
                                     House Party 2  0.574165
                                     Trainspotting  0.527721
         Harold & Kumar Escape from Guantanamo Bay  0.518864
  Trailer Park Boys: Say Goodnight to the Bad Guys  0.515928
                                   American Psycho  0.508179
                 Harold & Kumar Go to White Castle  0.505160
                                    Satte Pe Satta  0.504158
                                        The Cruise  0.501748
                                          Superbad  0.499443
                          Ferris Bueller's Day Off  0.498512
```
---
##  📓 Notebook (eda_recommender)
Exploratory analysis and step-by-step pipeline:  
notebooks/eda_recommender.ipynb   

Includes:   
* Data exploration
* Preprocessing
* Model building
* Example recommendations
---
##  📓 Demo Notebook

A separate demo notebook demonstrates inference using precomputed embeddings:
- No training is performed
- All models are loaded from saved artifacts
- Recommendations are generated instantly
---


## 📊 Key Findings
- TF-IDF performs well for keyword-based similarity
- Word2Vec shows limited performance on short, repetitive text data
- BERT provides the most stable semantic representation
- Hybrid model achieves the best overall balance
---

## 📈 Future Improvements
This project can be extended with:
* Add evaluation metrics (Precision@K, Recall@K)
* Integrate FAISS for scalable nearest neighbor search
* Deploy with FastAPI or Streamlit
* Add collaborative filtering hybrid system
* Tune weighting strategy in hybrid model
