import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator
#load dataset from csv file
data = pd.read_csv("omicron.csv")
print(data.head())
print(data.isnull().sum())

#import additional libraries for text preprocessing
import nltk
import re
nltk.download('stopword')
stemmer = nltk.SnowballStemmer("english")
from nltk.corpus import stopwords
import string
stopword = set(stopwords.words('english'))  

#define a funtion to clean text data
def clean(text):
    text = str(text).lower()
    text = re.sub('\[.*?\]', '', text)
    text = re.sub('https?://\S+|www\.\S+', '', text)
    text = re.sub('<.*?>+', '', text)
    text = re.sub('[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub('\n', '', text)
    text = re.sub('\w*\d\w*', '', text)
    text = [word for word in text.split(' ') if word not in stopword]
    text = " ".join(text)
    return text

#apply cleaning function to the 'text' column indataset
data['text'] = data['text'].apply(clean)

# generate word cloud from the cleaned text 
text = " ".join(i for i in data.text)
stopwords = set(STOPWORDS)
wordcloud = WordCloud(stopwords=stopwords, background_color="white").generate(text)
plt.figure(figsize=(15, 10))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis("off")
plt.show()

# perform sentiment analysis using VADER
nltk.download('vader_lexicon')
sentiments = SentimentIntensityAnalyzer()

# extract sentiment scores for each text entry
data["Positive"] = [sentiments.polarity_scores(i)["pos"] for i in data["text"]]
data["Negative"] = [sentiments.polarity_scores(i)["neg"] for i in data["text"]]
data["Neutral"] = [sentiments.polarity_scores(i)["neu"] for i in data["text"]]

# keep only relevant columns
data = data[["text", "Positive", "Negative", "Neutral"]]
print(data.head())  
results

# sum up sentiment scores across all text entries
x = sum(data["Positive"])
y = sum(data["Negative"])
z = sum(data["Neutral"])

#define funtion to determine overall sentiment
def sentiment_score(a,b,c):
    if (a>b) and (a>c):
        print ("Positive ? ")
    elif (b>a) and (b>c):
        print ("Negative ? ")
    else:
        print ("Neutral ? ")

#call funtion with aggregated sentiment scores
sentiment_result = sentiment_score(x, y, z)
print(f"Overall sentiment: {sentiment_result}")




