"""
Module 4: Explainability (XAI) Module
Generates human-understandable justifications using SHAP and LIME.
"""
import numpy as np
import config


class ExplainabilityEngine:
    """Generates explanations for model predictions using SHAP and LIME."""

    def __init__(self, detector):
        self.detector = detector
        self.shap_available = False
        self.lime_available = False
        self._init_explainers()

    def _init_explainers(self):
        try:
            import shap
            self.shap_available = True
        except ImportError:
            print("[XAI] SHAP not available")

        try:
            from lime.lime_text import LimeTextExplainer
            self.lime_explainer = LimeTextExplainer(class_names=['Not Bullying', 'Cyberbullying'])
            self.lime_available = True
        except ImportError:
            print("[XAI] LIME not available")

    def _predict_proba_for_lime(self, texts):
        """Wrapper for LIME compatibility."""
        results = []
        for text in texts:
            result = self.detector.predict(text)
            conf = result['confidence']
            pred = result['prediction']
            if pred == 1:
                results.append([1 - conf, conf])
            else:
                results.append([conf, 1 - conf])
        return np.array(results)

    def explain_lime(self, text, num_features=None):
        """Generate LIME explanation."""
        num_features = num_features or config.LIME_NUM_FEATURES
        if not self.lime_available:
            return self._fallback_explanation(text)
        try:
            exp = self.lime_explainer.explain_instance(
                text, self._predict_proba_for_lime,
                num_features=num_features,
                num_samples=config.LIME_NUM_SAMPLES
            )
            feature_weights = exp.as_list()
            return {
                'method': 'LIME',
                'features': [{'word': w, 'weight': round(float(s), 4)} for w, s in feature_weights],
                'positive_features': [{'word': w, 'weight': round(float(s), 4)} for w, s in feature_weights if s > 0],
                'negative_features': [{'word': w, 'weight': round(float(s), 4)} for w, s in feature_weights if s < 0],
            }
        except Exception as e:
            print(f"[XAI] LIME error: {e}")
            return self._fallback_explanation(text)

    def explain_shap(self, text):
        """Generate SHAP explanation."""
        if not self.shap_available or not self.detector.model_loaded:
            return self._fallback_explanation(text)
        try:
            import shap
            tokenizer = self.detector.tokenizer
            model = self.detector.model
            device = self.detector.device

            def predict_fn(texts):
                import torch
                results = []
                for t in texts:
                    inputs = tokenizer(t, return_tensors='pt', truncation=True,
                                       max_length=config.MAX_SEQ_LENGTH, padding='max_length')
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    with torch.no_grad():
                        out = model(**inputs)
                        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()[0]
                    results.append(probs)
                return np.array(results)

            explainer = shap.Explainer(predict_fn, tokenizer, output_names=['Not Bullying', 'Cyberbullying'])
            shap_values = explainer([text])
            words = shap_values.data[0]
            values = shap_values.values[0]

            if len(values.shape) > 1:
                values = values[:, 1]

            features = []
            for w, v in zip(words, values):
                if w.strip():
                    features.append({'word': str(w), 'weight': round(float(v), 4)})
            features.sort(key=lambda x: abs(x['weight']), reverse=True)

            return {
                'method': 'SHAP',
                'features': features[:15],
                'positive_features': [f for f in features if f['weight'] > 0][:10],
                'negative_features': [f for f in features if f['weight'] < 0][:10],
            }
        except Exception as e:
            print(f"[XAI] SHAP error: {e}")
            return self._fallback_explanation(text)

    def _fallback_explanation(self, text):
        """Keyword-based fallback explanation."""
        offensive = {
            'hate': 0.8, 'stupid': 0.6, 'ugly': 0.7, 'idiot': 0.65, 'loser': 0.6,
            'kill': 0.9, 'die': 0.85, 'fat': 0.55, 'dumb': 0.5, 'trash': 0.6,
            'worthless': 0.75, 'disgusting': 0.65, 'pathetic': 0.6, 'moron': 0.6,
            'freak': 0.55, 'horrible': 0.5, 'terrible': 0.45, 'worst': 0.4,
            'bitch': 0.8, 'bastard': 0.7, 'damn': 0.3, 'suck': 0.4,
        }
        positive = {
            'love': -0.5, 'kind': -0.4, 'nice': -0.35, 'beautiful': -0.4,
            'smart': -0.3, 'amazing': -0.35, 'great': -0.3, 'good': -0.25,
            'friend': -0.3, 'happy': -0.35, 'wonderful': -0.4, 'help': -0.25,
        }
        words = text.lower().split()
        features = []
        for w in words:
            if w in offensive:
                features.append({'word': w, 'weight': offensive[w]})
            elif w in positive:
                features.append({'word': w, 'weight': positive[w]})
            else:
                features.append({'word': w, 'weight': 0.0})
        features.sort(key=lambda x: abs(x['weight']), reverse=True)
        return {
            'method': 'Keyword Heuristic',
            'features': features[:15],
            'positive_features': [f for f in features if f['weight'] > 0][:10],
            'negative_features': [f for f in features if f['weight'] < 0][:10],
        }

    def explain(self, text, method='lime'):
        """Generate explanation using specified method."""
        if method == 'shap':
            return self.explain_shap(text)
        elif method == 'lime':
            return self.explain_lime(text)
        else:
            return self._fallback_explanation(text)

    def get_attention_weights(self, text):
        """Extract attention weights from the model for visualization."""
        if not self.detector.model_loaded:
            return {'tokens': text.split(), 'weights': [0.5] * len(text.split())}
        try:
            import torch
            inputs = self.detector.tokenizer(
                text, return_tensors='pt', truncation=True,
                max_length=config.MAX_SEQ_LENGTH, padding=True
            )
            inputs = {k: v.to(self.detector.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.detector.model(**inputs, output_attentions=True)
            attentions = outputs.attentions
            last_layer = attentions[-1]
            avg_attention = last_layer.mean(dim=1)[0]
            cls_attention = avg_attention[0].cpu().numpy()
            tokens = self.detector.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            # Filter special tokens
            filtered = [(t, float(w)) for t, w in zip(tokens, cls_attention) if t not in ['[CLS]','[SEP]','[PAD]']]
            if filtered:
                tokens_f, weights_f = zip(*filtered)
                max_w = max(weights_f) if max(weights_f) > 0 else 1
                weights_f = [w/max_w for w in weights_f]
            else:
                tokens_f, weights_f = [], []
            return {'tokens': list(tokens_f), 'weights': list(weights_f)}
        except Exception as e:
            print(f"[XAI] Attention error: {e}")
            words = text.split()
            return {'tokens': words, 'weights': [0.5]*len(words)}
