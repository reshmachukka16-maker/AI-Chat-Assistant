
import os
import random
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "chatbot_model.pkl"
)

INTENTS_PATH = os.path.join(
    BASE_DIR, "model", "intents.pkl"
)


class ChatBot:

    def __init__(self):

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Model missing. Run python train_model.py first."
            )

        self.model = joblib.load(MODEL_PATH)
        self.intents = joblib.load(INTENTS_PATH)

        self.user_name = None

    def get_response(self, message):

        text = message.strip()

        if not text:
            return "Please type a message."

        # Remember user's name
        lower = text.lower()

        if lower.startswith("my name is "):
            self.user_name = text[11:].strip().title()

            return (
                f"Nice to meet you, {self.user_name}!"
            )

        if lower in [
            "what is my name",
            "do you know my name",
            "who am i"
        ]:

            if self.user_name:
                return f"Your name is {self.user_name}."

            return "You haven't told me your name yet."

        # Predict user intent
        probabilities = self.model.predict_proba([text])[0]

        best_index = probabilities.argmax()

        confidence = float(probabilities[best_index])

        predicted_tag = self.model.classes_[best_index]

        # Handle unknown questions
        if confidence < 0.12:
            return (
                "I'm not sure I understood that. "
                "Please ask another question."
            )

        # Find matching response
        intent = next(
            (
                item for item in self.intents
                if item["tag"] == predicted_tag
            ),
            None
        )

        if not intent:
            return "Sorry, I couldn't find an answer."

        return random.choice(intent["responses"])
