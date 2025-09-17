# Simple Rule-Based Chatbot 

# 1) Install required packages
!pip install nltk

# 2) Imports
import nltk
import re
import random
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt")
nltk.download("punkt_tab") 
nltk.download("stopwords")

# 3) Define knowledge base (FAQs)
faq_data = {
    "hello": "Hello! 👋 How can I help you today?",
    "hi": "Hi there! What can I do for you?",
    "how are you": "I'm just a bot 😅, but I'm doing great! How about you?",
    "order status": "You can check your order status by logging into your account under 'My Orders'.",
    "refund": "Refunds are processed within 5-7 business days after approval.",
    "shipping": "We offer free shipping on orders above $50. 🚚",
    "delivery time": "Delivery usually takes 3-5 business days depending on your location.",
    "payment methods": "We accept Credit/Debit cards, UPI, Net Banking, and PayPal.",
    "bye": "Goodbye! 👋 Have a great day!"
}

# 4) Preprocess text
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9 ]", "", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stopwords.words("english")]
    return tokens

# 5) Find best response
def get_response(user_input):
    tokens = preprocess(user_input)
    if not tokens:
        return "Could you rephrase that?"

    # Match based on overlap with FAQ keys
    max_overlap = 0
    best_response = "I'm not sure about that. Could you give me more details?"
    
    for question, answer in faq_data.items():
        question_tokens = preprocess(question)
        overlap = len(set(tokens) & set(question_tokens))
        
        if overlap > max_overlap:
            max_overlap = overlap
            best_response = answer

    return best_response

# 6) Run chatbot loop
print("🤖 Customer Service Chatbot (type 'exit' to quit)")
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit", "bye"]:
        print("Bot:", faq_data["bye"])
        break
    response = get_response(user_input)
    print("Bot:", response)
