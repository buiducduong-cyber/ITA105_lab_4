import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
import re
import unicodedata
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer 
from underthesea import word_tokenize
from gensim.models import Word2Vec 
df_1 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab4\\ITA105_Lab_4_Hotel_reviews.csv")
df_2 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab4\\ITA105_Lab_4_Match_comments.csv")
df_3 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab4\\ITA105_Lab_4_Player_feedback.csv")
df_4 = pd.read_csv("C:\\FPT Polytechnic\\Tiền xử lý dữ liệu\\Labs\\Lab4\\ITA105_Lab_4_Album_reviews.csv")

def explore_data(df):
    print("Shape:", df.shape)
    print("\nColumns:", df.columns)
    print("\nInfo:")
    print(df.info())
    print("\nMissing values:")
    print(df.isnull().sum())
def handle_missing(df, text_col):
    df = df.dropna(subset=[text_col])
    return df
def label_encode(df, columns):
    df_copy = df.copy()
    le = LabelEncoder()   
    for col in columns:
        df_copy[col] = le.fit_transform(df_copy[col])    
    return df_copy
def one_hot_encode(df, columns):
    df_copy = df.copy()
    df_copy = pd.get_dummies(df_copy, columns=columns)
    return df_copy
vietnamese_stopwords = [
    "và", "là", "của", "có", "cho", "một", "những",
    "được", "không", "ở", "trong", "khi", "đó",
    "với", "rất", "thì", "lại"
]
def remove_accents(text):
    text = unicodedata.normalize('NFD', text)
    text = text.encode('ascii', 'ignore').decode('utf-8')
    return text
def preprocess_text_vietnamese(df, text_col):
    def clean_text(text):
        text = text.lower()
        text = remove_accents(text)
        text = re.sub(r"[^\w\s]", "", text)
        tokens = word_tokenize(text)
        tokens = [w for w in tokens if w not in vietnamese_stopwords]       
        return tokens    
    df["tokens"] = df[text_col].apply(clean_text)
    return df["tokens"]
def create_tfidf(df, token_col, max_features=500):
    df_copy = df.copy()
    df_copy["clean_text"] = df_copy[token_col].apply(lambda x: " ".join(x))
    tfidf = TfidfVectorizer(max_features=max_features)
    tfidf_matrix = tfidf.fit_transform(df_copy["clean_text"])
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=tfidf.get_feature_names_out())
    return tfidf_df
#Bài 1
def bai_1():
    explore_data(df_1)
    for col in ['review_text','hotel_name','customer_type']:
        df_1 = handle_missing(df_1, col)
    print("\nSau khi xử lý thiếu dữ liệu:")
    explore_data(df_1)
    df_1_encoded = label_encode(df_1, ['hotel_name', 'customer_type','review_text'])
    print("\nSau khi label encoding:")
    print(df_1_encoded)
    df_1_onehot = one_hot_encode(df_1, ['hotel_name', 'customer_type','review_text'])
    print("\nSau khi one-hot encoding:")
    print(df_1_onehot)
    df_1['review_clean'] = preprocess_text_vietnamese(df_1, 'review_text')
    print("\nSau khi xử lý văn bản:")
    print(df_1[['review_text', 'review_clean']].head())
    tfidf_df = create_tfidf(df_1, 'review_clean')
    print("\nTF-IDF matrix:")
    print(tfidf_df.head())

#Bài 2
def bai_2():
    explore_data(df_2)
    for col in ['team','author','comment_text']:
        df_2 = handle_missing(df_2, col)
    print("\nSau khi xử lý thiếu dữ liệu:")
    explore_data(df_2)
    df_2_encoded = label_encode(df_2, ['team', 'author','comment_text'])
    print("\nSau khi label encoding:")
    print(df_2_encoded)
    df_2_onehot = one_hot_encode(df_2, ['team', 'author','comment_text'])
    print("\nSau khi one-hot encoding:")
    print(df_2_onehot)
    df_2['comment_clean'] = preprocess_text_vietnamese(df_2, 'comment_text')
    print("\nSau khi xử lý văn bản:")
    print(df_2[['comment_text', 'comment_clean']].head())
    tfidf_df_2 = create_tfidf(df_2, 'comment_clean')
    print("\nTF-IDF matrix:")
    print(tfidf_df_2.head())    

#Bài 3
def bai_3():
    explore_data(df_3)
    for col in ['player_type ','feedback_text','device']:
        df_3 = handle_missing(df_3, col)
    print("\nSau khi xử lý thiếu dữ liệu:")
    explore_data(df_3) 
    df_3_encoded = label_encode(df_3, ['player_type ','feedback_text','device'])
    print("\nSau khi label encoding:")
    print(df_3_encoded)
    df_3_onehot = one_hot_encode(df_3, ['player_type ','feedback_text','device'])
    print("\nSau khi one-hot encoding:")
    print(df_3_onehot)
    df_3['feedback_clean'] = preprocess_text_vietnamese(df_3, 'feedback_text')
    print("\nSau khi xử lý văn bản:")
    print(df_3[['feedback_text', 'feedback_clean']].head())
    tfidf_df_3 = create_tfidf(df_3, 'feedback_clean')
    print("\nTF-IDF matrix:")
    print(tfidf_df_3.head())

#Bài 4
def bai_4():
    explore_data(df_4)
    for col in ['genre','platform','review_text']:
        df_4 = handle_missing(df_4, col)
    print("\nSau khi xử lý thiếu dữ liệu:")
    explore_data(df_4)
    df_4_encoded = label_encode(df_4, ['genre', 'platform','review_text'])
    print("\nSau khi label encoding:")
    print(df_4_encoded)
    df_4_onehot = one_hot_encode(df_4, ['genre', 'platform','review_text'])
    print("\nSau khi one-hot encoding:")
    print(df_4_onehot)
    df_4['review_clean'] = preprocess_text_vietnamese(df_4, 'review_text')
    print("\nSau khi xử lý văn bản:")
    print(df_4[['review_text', 'review_clean']].head())
    tfidf_df_4 = create_tfidf(df_4, 'review_clean')
    print("\nTF-IDF matrix:")
    print(tfidf_df_4.head())