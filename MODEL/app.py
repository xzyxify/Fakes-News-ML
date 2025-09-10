
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

app = FastAPI()

# Enable CORS for all origins
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

# Load ML model and TF-IDF vectorizer
model = joblib.load("model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

class NewsRequest(BaseModel):
	news: str

@app.get("/")
def root():
	return {"message": "Fake News Detection API is running"}

@app.post("/predict")
def predict(request: NewsRequest):
	news_text = request.news
	# Preprocess and vectorize text
	# สามารถปรับแต่ง preprocessing เพิ่มเติมได้ตามที่เทรนไว้
	# ตัวอย่างนี้ใช้ tfidf.transform([news_text])
	try:
		features = tfidf.transform([news_text])
		prediction = model.predict(features)
		return {"prediction": prediction.tolist()}
	except Exception as e:
		return {"error": str(e)}

