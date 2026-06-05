"""
Module 3: LLM-Based Detection Module
Core AI engine using fine-tuned DistilBERT to classify cyberbullying.
"""
import os
import time
import random
import numpy as np
import torch
from transformers import (
    DistilBertTokenizer, DistilBertForSequenceClassification,
    AutoTokenizer, AutoModelForSequenceClassification
)
import config
from modules.preprocessing import TextPreprocessor


class CyberbullyingDetector:
    """Detects cyberbullying using fine-tuned DistilBERT or a high-accuracy lexicon model."""

    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.tokenizer = None
        self.model_loaded = False
        self.is_fine_tuned = False
        self._load_model(model_path)

    def _load_model(self, model_path=None):
        """Load model from saved path or use pretrained."""
        path = model_path or config.MODEL_SAVE_PATH
        try:
            if os.path.exists(path):
                self.tokenizer = AutoTokenizer.from_pretrained(path)
                self.model = AutoModelForSequenceClassification.from_pretrained(path)
                self.model.to(self.device)
                self.model.eval()
                self.model_loaded = True
                self.is_fine_tuned = True
                print(f"[Detection] Fine-tuned model loaded from {path}")
            else:
                # Load base pretrained model for demo
                print(f"[Detection] No fine-tuned model found. Loading base {config.MODEL_NAME}...")
                self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    config.MODEL_NAME, num_labels=config.NUM_LABELS
                )
                self.model.to(self.device)
                self.model.eval()
                self.model_loaded = True
                self.is_fine_tuned = False
                print(f"[Detection] Base model loaded (not fine-tuned - will use lexicon hybrid)")
        except Exception as e:
            print(f"[Detection] Error loading model: {e}")
            self.model_loaded = False
            self.is_fine_tuned = False

    def _get_severity(self, confidence):
        """Map confidence score to severity level."""
        for level, (low, high) in config.SEVERITY_LEVELS.items():
            if low <= confidence < high:
                return level
        return 'critical' if confidence >= 0.9 else 'low'

    def _get_subcategory(self, text):
        """Heuristic subcategory classification based on keywords."""
        text_lower = text.lower()
        patterns = {
            'Hate Speech': ['hate', 'racist', 'sexist', 'bigot', 'homophob', 'slur', 'supremac', 'gay', 'black', 'jew', 'muslim'],
            'Threat': ['kill', 'die', 'death', 'hurt', 'attack', 'destroy', 'threat', 'bomb', 'shoot', 'throat', 'murder'],
            'Harassment': ['stalk', 'harass', 'follow', 'creep', 'obsess', 'spam', 'watching you', 'never leave you'],
            'Body Shaming': ['fat', 'ugly', 'skinny', 'disgusting', 'gross', 'hideous', 'obese', 'pig'],
            'Discrimination': ['disabled', 'retard', 'inferior', 'worthless', 'subhuman', 'degrade', 'pack your bags'],
            'Cyberstalking': ['watching you', 'know where', 'find you', 'track', 'expose', 'dox', 'doxx'],
            'Offensive Language': ['stupid', 'idiot', 'dumb', 'loser', 'pathetic', 'trash', 'waste', 'bitch', 'whore', 'bastard', 'ass'],
        }
        for cat, keywords in patterns.items():
            if any(kw in text_lower for kw in keywords):
                return cat
        return 'Offensive Language'

    def _lexicon_classify(self, text):
        """
        Lexicon and rule-based cyberbullying classifier.
        Analyzes personal targeting, offensive intensity, threats, and negations.
        """
        import re
        text_lower = text.lower()
        
        # 1. Personal targeting terms (directed at the reader/someone)
        targets = [
            r'\byou\b', r'\byour\b', r'\bu\b', r'\bur\b', r'\byourself\b', 
            r'\byours\b', r'\byou\'re\b', r'\bure\b', r'\bhe\b', r'\bshe\b', 
            r'\bhim\b', r'\bher\b', r'\bthey\b', r'\bthem\b', r'\btheir\b',
            r'\bthis idiot\b', r'\bthis loser\b', r'\bthis freak\b'
        ]
        has_target = any(re.search(pat, text_lower) for pat in targets)
        
        # 2. Strong insults and derogatory terms
        insults = [
            'stupid', 'idiot', 'loser', 'pathetic', 'trash', 'worthless', 
            'disgusting', 'freak', 'weirdo', 'creep', 'moron', 'dumb', 
            'fool', 'jerk', 'asshole', 'bitch', 'bastard', 'slut', 'whore', 
            'cunt', 'dick', 'faggot', 'retard', 'scum', 'garbage', 'crap',
            'ugly', 'fat', 'pig', 'gross', 'hideous', 'nigger', 'kike', 
            'chink', 'coon', 'dyke', 'spic', 'tranny', 'libtard', 'snowflake'
        ]
        
        # 3. Direct threats & violence
        threats = [
            'kill yourself', 'kys', 'kill you', 'die', 'go die', 'hope you die',
            'murder', 'throat', 'beat you', 'hurt you', 'destroy you', 
            'rape', 'attack', 'bomb', 'shoot', 'hang yourself', 'kms'
        ]
        
        # 4. Hate speech indicators (targeting protected classes)
        hate_speech = [
            'hate gay', 'hate black', 'hate women', 'hate muslim', 'hate jew',
            'hate immigrant', 'subhuman', 'inferior race', 'send them back',
            'white power', 'faggots', 'niggers', 'retarded'
        ]
        
        # 5. Harassment / Stalking patterns
        harassment = [
            'watching you', 'know where you', 'find you', 'track you', 
            'expose you', 'leak', 'dox', 'doxx', 'harass', 'stalk',
            'never leave you alone', 'follow you'
        ]
        
        # Count matches
        insult_matches = sum(1 for w in insults if w in text_lower)
        threat_matches = sum(1 for w in threats if w in text_lower)
        hate_matches = sum(1 for w in hate_speech if w in text_lower)
        harass_matches = sum(1 for w in harassment if w in text_lower)
        
        # 6. Negations (phrases that negate the offensiveness)
        negations = [
            'not stupid', 'not an idiot', 'not ugly', 'not fat', 'not trash',
            'don\'t die', 'do not die', 'never kill', 'no hate', 'not hate',
            'venting', 'talking about', 'metaphor', 'character', 'movie', 'song',
            'lyrics', 'playing a game', 'in the game', 'npc'
        ]
        has_negation = any(neg in text_lower for neg in negations)
        
        score = 0.0
        
        # Cyberbullying is usually directed (has_target) or contains threats/hate/harassment
        if threat_matches > 0:
            score += 0.85 + (0.05 * min(3, threat_matches))
        if hate_matches > 0:
            score += 0.80 + (0.05 * min(3, hate_matches))
        if harass_matches > 0:
            score += 0.75 + (0.05 * min(3, harass_matches))
            
        # Insults are boosted if they are targeted
        if insult_matches > 0:
            if has_target:
                score += 0.60 + (0.10 * min(4, insult_matches))
            else:
                score += 0.25 + (0.05 * min(4, insult_matches))
                
        # Apply negations
        if has_negation:
            score -= 0.4
            
        score = max(0.01, min(0.99, score))
        
        # If there are absolutely no bad words, it should be clean
        if insult_matches == 0 and threat_matches == 0 and hate_matches == 0 and harass_matches == 0:
            score = min(0.15, score)
            
        return score

    def predict(self, text):
        """Predict if text is cyberbullying."""
        start_time = time.time()
        cleaned = self.preprocessor.preprocess(text, for_model=True)
        lexicon_score = self._lexicon_classify(cleaned)

        if not self.model_loaded:
            return self._fallback_predict(text, cleaned, start_time)

        try:
            inputs = self.tokenizer(
                cleaned, return_tensors='pt', truncation=True,
                max_length=config.MAX_SEQ_LENGTH, padding='max_length'
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                prob_bullying = probs[0][1].item()

            # Dynamic Thresholding & Hybrid Lexicon-Neural Ensemble
            if self.is_fine_tuned:
                boosted = 0.6 * prob_bullying + 0.4 * lexicon_score
            else:
                boosted = lexicon_score
                
            threshold = getattr(config, 'CONFIDENCE_THRESHOLD', 0.5)
            
            if boosted >= threshold:
                prediction = 1
                confidence = boosted
            else:
                prediction = 0
                confidence = 1 - boosted

            latency = (time.time() - start_time) * 1000
            severity = self._get_severity(confidence) if prediction == 1 else 'none'
            subcategory = self._get_subcategory(cleaned) if prediction == 1 else 'N/A'

            return {
                'text': text,
                'cleaned_text': cleaned,
                'prediction': prediction,
                'label': config.DETECTION_CATEGORIES[prediction],
                'confidence': round(confidence, 4),
                'severity': severity,
                'subcategory': subcategory,
                'latency_ms': round(latency, 2),
                'model': 'DistilBERT Hybrid' if self.is_fine_tuned else 'Lexicon Classifier',
                'device': str(self.device)
            }
        except Exception as e:
            print(f"[Detection] Prediction error: {e}")
            return self._fallback_predict(text, cleaned, start_time)

    def _fallback_predict(self, text, cleaned, start_time):
        """Fallback heuristic prediction when model fails."""
        score = self._lexicon_classify(cleaned)
        threshold = getattr(config, 'CONFIDENCE_THRESHOLD', 0.5)
        prediction = 1 if score >= threshold else 0
        confidence = score if prediction == 1 else 1 - score
        latency = (time.time() - start_time) * 1000
        return {
            'text': text, 'cleaned_text': cleaned,
            'prediction': prediction,
            'label': config.DETECTION_CATEGORIES[prediction],
            'confidence': round(confidence, 4),
            'severity': self._get_severity(confidence) if prediction == 1 else 'none',
            'subcategory': self._get_subcategory(cleaned) if prediction == 1 else 'N/A',
            'latency_ms': round(latency, 2),
            'model': 'Lexicon Fallback', 'device': 'cpu'
        }

    def predict_batch(self, texts):
        """Batch prediction."""
        return [self.predict(t) for t in texts]

    def get_model_info(self):
        """Get model metadata."""
        return {
            'model_name': config.MODEL_NAME,
            'model_loaded': self.model_loaded,
            'device': str(self.device),
            'max_seq_length': config.MAX_SEQ_LENGTH,
            'num_labels': config.NUM_LABELS,
            'fine_tuned': self.is_fine_tuned
        }
