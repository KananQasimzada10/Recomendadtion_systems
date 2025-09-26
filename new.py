import pickle
import pandas as pd

# Load trained model from pickle
with open("catboost_model.pkl", "rb") as f:
    model = pickle.load(f)
    

def make_prediction(input_data: pd.DataFrame):

    return model.predict(input_data)


sample_input = pd.DataFrame([{
    'movieYear': 2010,
    'Adventure': 0,
    'Comedy': 0,
    'Action': 0,
    'Mystery': 0,
    'Crime': 0,
    'Thriller': 0,
    'Drama': 1,
    'Animation': 0,
    'Children': 0,
    'Horror': 0,
    'Documentary': 0,
    'Sci-Fi': 0,
    'Fantasy': 0,
    'Film-Noir': 0,
    'Western': 0,
    'Musical': 1,
    'Romance': 1,
    '(no genres listed)': 0,
    'War': 0,
    'userViews': 15,
    'userMeans': 4.2
}])

pred = make_prediction(sample_input)
print("Predicted rating:", pred[0])