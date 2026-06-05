"""
Module 7: Database Management Module
Handles all database operations using SQLAlchemy with SQLite.
Stores posts, predictions, explanations, and moderator actions.
"""
import os
import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, Boolean, Enum
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, scoped_session
import config

Base = declarative_base()


class FlaggedPost(Base):
    """Stores all analyzed posts with their predictions."""
    __tablename__ = 'flagged_posts'

    id = Column(Integer, primary_key=True, autoincrement=True)
    text = Column(Text, nullable=False)
    source = Column(String(50), default='unknown')  # twitter, reddit, facebook
    author = Column(String(100), default='anonymous')
    prediction = Column(Integer, nullable=False)  # 0 or 1
    prediction_label = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=False)
    severity = Column(String(20), default='low')
    subcategory = Column(String(50), default='General')
    explanation_shap = Column(Text, default='{}')
    explanation_lime = Column(Text, default='{}')
    attention_data = Column(Text, default='{}')
    moderator_action = Column(String(20), default='pending')  # pending, confirmed, rejected
    moderator_notes = Column(Text, default='')
    reviewed_by = Column(String(100), default='')
    reviewed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    is_archived = Column(Boolean, default=False)

    def to_dict(self):
        return {
            'id': self.id,
            'text': self.text,
            'source': self.source,
            'author': self.author,
            'prediction': self.prediction,
            'prediction_label': self.prediction_label,
            'confidence': round(self.confidence, 4),
            'severity': self.severity,
            'subcategory': self.subcategory,
            'explanation_shap': json.loads(self.explanation_shap) if self.explanation_shap else {},
            'explanation_lime': json.loads(self.explanation_lime) if self.explanation_lime else {},
            'attention_data': json.loads(self.attention_data) if self.attention_data else {},
            'moderator_action': self.moderator_action,
            'moderator_notes': self.moderator_notes,
            'reviewed_by': self.reviewed_by,
            'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'is_archived': self.is_archived
        }


class FeedbackLog(Base):
    """Stores moderator feedback for model retraining."""
    __tablename__ = 'feedback_log'

    id = Column(Integer, primary_key=True, autoincrement=True)
    post_id = Column(Integer, nullable=False)
    original_prediction = Column(Integer, nullable=False)
    corrected_label = Column(Integer, nullable=True)
    feedback_type = Column(String(20), nullable=False)  # confirm, reject, relabel
    moderator = Column(String(100), default='admin')
    notes = Column(Text, default='')
    used_for_retraining = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'post_id': self.post_id,
            'original_prediction': self.original_prediction,
            'corrected_label': self.corrected_label,
            'feedback_type': self.feedback_type,
            'moderator': self.moderator,
            'notes': self.notes,
            'used_for_retraining': self.used_for_retraining,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class SystemMetrics(Base):
    """Stores system performance metrics over time."""
    __tablename__ = 'system_metrics'

    id = Column(Integer, primary_key=True, autoincrement=True)
    total_processed = Column(Integer, default=0)
    total_flagged = Column(Integer, default=0)
    total_confirmed = Column(Integer, default=0)
    total_rejected = Column(Integer, default=0)
    avg_confidence = Column(Float, default=0.0)
    avg_latency_ms = Column(Float, default=0.0)
    accuracy = Column(Float, default=0.0)
    precision_score = Column(Float, default=0.0)
    recall_score = Column(Float, default=0.0)
    f1_score = Column(Float, default=0.0)
    timestamp = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'total_processed': self.total_processed,
            'total_flagged': self.total_flagged,
            'total_confirmed': self.total_confirmed,
            'total_rejected': self.total_rejected,
            'avg_confidence': round(self.avg_confidence, 4),
            'avg_latency_ms': round(self.avg_latency_ms, 2),
            'accuracy': round(self.accuracy, 4),
            'precision_score': round(self.precision_score, 4),
            'recall_score': round(self.recall_score, 4),
            'f1_score': round(self.f1_score, 4),
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }


class DatabaseManager:
    """Manages all database operations."""

    def __init__(self, db_path=None):
        if db_path is None:
            db_path = config.DATABASE_URI
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.engine = create_engine(f'sqlite:///{db_path}', echo=False)
        Base.metadata.create_all(self.engine)
        session_factory = sessionmaker(bind=self.engine)
        self.Session = scoped_session(session_factory)

    def seed_database(self):
        """Pre-populates the database with realistic flagged posts for analytics and testing."""
        session = self.Session()
        try:
            # Check if database is already seeded
            count = session.query(FlaggedPost).count()
            if count > 0:
                print("[Database] Database already has data. Skipping seeder.")
                return False

            print("[Database] Seeding database with realistic demonstration data...")
            import random
            from datetime import datetime, timedelta
            
            # 10 realistic seed posts with various classifications, sources, and status
            seeds = [
                # Cyberbullying (Confirmed)
                {
                    "text": "Go kill yourself you useless piece of trash, nobody wants you here.",
                    "source": "twitter", "author": "hater_101",
                    "prediction": 1, "prediction_label": "Cyberbullying",
                    "confidence": 0.9654, "severity": "critical", "subcategory": "Threat",
                    "moderator_action": "confirmed", "moderator_notes": "Extreme online threat. Confirmed.",
                    "reviewed_by": "admin", "reviewed_at": datetime.utcnow() - timedelta(hours=4)
                },
                {
                    "text": "Look at this fat disgusting pig trying to wear a dress, what an absolute freak.",
                    "source": "reddit", "author": "troll_hunter",
                    "prediction": 1, "prediction_label": "Cyberbullying",
                    "confidence": 0.8872, "severity": "high", "subcategory": "Body Shaming",
                    "moderator_action": "confirmed", "moderator_notes": "Severe harassment and body shaming.",
                    "reviewed_by": "admin", "reviewed_at": datetime.utcnow() - timedelta(hours=3)
                },
                {
                    "text": "You are the dumbest person alive, go jump in front of a train you stupid loser.",
                    "source": "facebook", "author": "mean_girl99",
                    "prediction": 1, "prediction_label": "Cyberbullying",
                    "confidence": 0.9412, "severity": "critical", "subcategory": "Threat",
                    "moderator_action": "confirmed", "moderator_notes": "Violent suicide encouragement.",
                    "reviewed_by": "admin", "reviewed_at": datetime.utcnow() - timedelta(hours=2)
                },
                # Cyberbullying (Rejected - False Positive)
                {
                    "text": "Man, this homework is killing me, I hate school so much right now.",
                    "source": "twitter", "author": "student_struggles",
                    "prediction": 1, "prediction_label": "Cyberbullying",
                    "confidence": 0.7240, "severity": "medium", "subcategory": "Offensive Language",
                    "moderator_action": "rejected", "moderator_notes": "Metaphorical use of 'killing' and venting about school. Safe.",
                    "reviewed_by": "admin", "reviewed_at": datetime.utcnow() - timedelta(hours=6)
                },
                # Cyberbullying (Pending Review)
                {
                    "text": "Shut up you absolute idiot, no one asked for your trash opinion.",
                    "source": "twitter", "author": "angry_gamer",
                    "prediction": 1, "prediction_label": "Cyberbullying",
                    "confidence": 0.7854, "severity": "medium", "subcategory": "Offensive Language",
                    "moderator_action": "pending", "moderator_notes": ""
                },
                {
                    "text": "You don't belong in this country, pack your bags and go back where you came from.",
                    "source": "facebook", "author": "xenophobe_max",
                    "prediction": 1, "prediction_label": "Cyberbullying",
                    "confidence": 0.8932, "severity": "high", "subcategory": "Discrimination",
                    "moderator_action": "pending", "moderator_notes": ""
                },
                {
                    "text": "I know where you live and I'm watching your house every single day.",
                    "source": "reddit", "author": "creepy_stalker",
                    "prediction": 1, "prediction_label": "Cyberbullying",
                    "confidence": 0.9124, "severity": "critical", "subcategory": "Cyberstalking",
                    "moderator_action": "pending", "moderator_notes": ""
                },
                # Safe Detections (Confirmed)
                {
                    "text": "Sending love and positive thoughts to everyone today! Have a wonderful weekend.",
                    "source": "twitter", "author": "kindness_spread",
                    "prediction": 0, "prediction_label": "Not Cyberbullying",
                    "confidence": 0.9854, "severity": "none", "subcategory": "N/A",
                    "moderator_action": "confirmed", "moderator_notes": "Very positive post.",
                    "reviewed_by": "admin", "reviewed_at": datetime.utcnow() - timedelta(hours=5)
                },
                {
                    "text": "Had a great discussion in biology class today about renewable energy.",
                    "source": "facebook", "author": "studious_student",
                    "prediction": 0, "prediction_label": "Not Cyberbullying",
                    "confidence": 0.9521, "severity": "none", "subcategory": "N/A",
                    "moderator_action": "confirmed", "moderator_notes": "Educational safe content.",
                    "reviewed_by": "admin", "reviewed_at": datetime.utcnow() - timedelta(hours=8)
                },
                {
                    "text": "Just adopted a sweet golden retriever rescue pup, my heart is so full!",
                    "source": "reddit", "author": "dog_lover",
                    "prediction": 0, "prediction_label": "Not Cyberbullying",
                    "confidence": 0.9912, "severity": "none", "subcategory": "N/A",
                    "moderator_action": "confirmed", "moderator_notes": "Harmless pet post.",
                    "reviewed_by": "admin", "reviewed_at": datetime.utcnow() - timedelta(hours=1)
                }
            ]

            # Write standard SHAP/LIME placeholders for seeder
            for idx, s in enumerate(seeds):
                created = datetime.utcnow() - timedelta(minutes=random.randint(10, 600))
                # Add fake feature weight details for explainability
                fake_lime = {
                    "method": "LIME",
                    "features": [
                        {"word": "kill" if "kill" in s["text"].lower() else "fat" if "fat" in s["text"].lower() else "stupid", "weight": 0.52},
                        {"word": "trash" if "trash" in s["text"].lower() else "freak" if "freak" in s["text"].lower() else "loser", "weight": 0.35}
                    ]
                }
                
                post = FlaggedPost(
                    text=s["text"], source=s["source"], author=s["author"],
                    prediction=s["prediction"], prediction_label=s["prediction_label"],
                    confidence=s["confidence"], severity=s["severity"], subcategory=s["subcategory"],
                    explanation_lime=json.dumps(fake_lime), explanation_shap="{}", attention_data="{}",
                    moderator_action=s["moderator_action"], moderator_notes=s["moderator_notes"],
                    reviewed_by=s.get("reviewed_by", ""), reviewed_at=s.get("reviewed_at", None),
                    created_at=created
                )
                session.add(post)
                session.flush() # Flush to get post ID
                
                # Also log feedback if already reviewed
                if s["moderator_action"] != "pending":
                    feedback = FeedbackLog(
                        post_id=post.id,
                        original_prediction=s["prediction"],
                        corrected_label=0 if s["moderator_action"] == "rejected" else 1,
                        feedback_type=s["moderator_action"],
                        moderator=s.get("reviewed_by", "admin"),
                        notes=s["moderator_notes"],
                        created_at=s.get("reviewed_at", datetime.utcnow())
                    )
                    session.add(feedback)
                    
            session.commit()
            print("[Database] Seeding complete! Added 10 realistic post detections.")
            return True
        except Exception as e:
            session.rollback()
            print(f"[Database] Seeding error: {e}")
            return False
        finally:
            session.close()

    def add_flagged_post(self, text, source, author, prediction, prediction_label,
                         confidence, severity, subcategory,
                         explanation_shap=None, explanation_lime=None, attention_data=None):
        """Add a new flagged post to the database."""
        session = self.Session()
        try:
            post = FlaggedPost(
                text=text,
                source=source,
                author=author,
                prediction=prediction,
                prediction_label=prediction_label,
                confidence=confidence,
                severity=severity,
                subcategory=subcategory,
                explanation_shap=json.dumps(explanation_shap or {}),
                explanation_lime=json.dumps(explanation_lime or {}),
                attention_data=json.dumps(attention_data or {})
            )
            session.add(post)
            session.commit()
            post_dict = post.to_dict()
            return post_dict
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_flagged_posts(self, limit=50, offset=0, status='all', severity='all'):
        """Retrieve flagged posts with optional filtering."""
        session = self.Session()
        try:
            query = session.query(FlaggedPost).filter(FlaggedPost.is_archived == False)

            if status != 'all':
                query = query.filter(FlaggedPost.moderator_action == status)
            if severity != 'all':
                query = query.filter(FlaggedPost.severity == severity)

            total = query.count()
            posts = query.order_by(FlaggedPost.created_at.desc()).offset(offset).limit(limit).all()
            return {
                'posts': [p.to_dict() for p in posts],
                'total': total,
                'limit': limit,
                'offset': offset
            }
        finally:
            session.close()

    def get_post_by_id(self, post_id):
        """Get a single post by ID."""
        session = self.Session()
        try:
            post = session.query(FlaggedPost).filter(FlaggedPost.id == post_id).first()
            return post.to_dict() if post else None
        finally:
            session.close()

    def update_moderator_action(self, post_id, action, notes='', moderator='admin'):
        """Update moderator action on a post."""
        session = self.Session()
        try:
            post = session.query(FlaggedPost).filter(FlaggedPost.id == post_id).first()
            if post:
                post.moderator_action = action
                post.moderator_notes = notes
                post.reviewed_by = moderator
                post.reviewed_at = datetime.utcnow()

                # Log feedback
                feedback = FeedbackLog(
                    post_id=post_id,
                    original_prediction=post.prediction,
                    corrected_label=0 if action == 'rejected' else 1,
                    feedback_type=action,
                    moderator=moderator,
                    notes=notes
                )
                session.add(feedback)
                session.commit()
                return post.to_dict()
            return None
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def delete_posts(self, post_ids):
        """Bulk delete posts by IDs."""
        session = self.Session()
        try:
            session.query(FlaggedPost).filter(FlaggedPost.id.in_(post_ids)).delete(synchronize_session=False)
            session.commit()
            return True
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()

    def get_statistics(self):
        """Get overall system statistics."""
        session = self.Session()
        try:
            total = session.query(FlaggedPost).count()
            flagged = session.query(FlaggedPost).filter(FlaggedPost.prediction == 1).count()
            confirmed = session.query(FlaggedPost).filter(FlaggedPost.moderator_action == 'confirmed').count()
            rejected = session.query(FlaggedPost).filter(FlaggedPost.moderator_action == 'rejected').count()
            pending = session.query(FlaggedPost).filter(FlaggedPost.moderator_action == 'pending').count()

            from sqlalchemy import func
            avg_conf = session.query(func.avg(FlaggedPost.confidence)).scalar() or 0

            # Severity breakdown
            severity_counts = {}
            for sev in ['low', 'medium', 'high', 'critical']:
                severity_counts[sev] = session.query(FlaggedPost).filter(
                    FlaggedPost.severity == sev,
                    FlaggedPost.prediction == 1
                ).count()

            # Source breakdown
            source_counts = {}
            for src in ['twitter', 'reddit', 'facebook']:
                source_counts[src] = session.query(FlaggedPost).filter(
                    FlaggedPost.source == src
                ).count()

            # Subcategory breakdown
            subcategory_counts = {}
            for sub in config.SUBCATEGORIES:
                subcategory_counts[sub] = session.query(FlaggedPost).filter(
                    FlaggedPost.subcategory == sub
                ).count()

            # Recent trend (last 24 hours by hour)
            from datetime import timedelta
            now = datetime.utcnow()
            hourly_trend = []
            for i in range(23, -1, -1):
                start = now - timedelta(hours=i+1)
                end = now - timedelta(hours=i)
                count = session.query(FlaggedPost).filter(
                    FlaggedPost.created_at >= start,
                    FlaggedPost.created_at < end,
                    FlaggedPost.prediction == 1
                ).count()
                hourly_trend.append({
                    'hour': end.strftime('%H:%M'),
                    'count': count
                })

            return {
                'total_processed': total,
                'total_flagged': flagged,
                'total_safe': total - flagged,
                'confirmed': confirmed,
                'rejected': rejected,
                'pending': pending,
                'avg_confidence': round(avg_conf, 4),
                'severity_breakdown': severity_counts,
                'source_breakdown': source_counts,
                'subcategory_breakdown': subcategory_counts,
                'hourly_trend': hourly_trend,
                'detection_rate': round(flagged / total * 100, 2) if total > 0 else 0
            }
        finally:
            session.close()

    def get_feedback_logs(self, limit=50):
        """Get recent feedback logs."""
        session = self.Session()
        try:
            logs = session.query(FeedbackLog).order_by(
                FeedbackLog.created_at.desc()
            ).limit(limit).all()
            return [l.to_dict() for l in logs]
        finally:
            session.close()

    def get_unretrained_feedback(self):
        """Get feedback not yet used for retraining."""
        session = self.Session()
        try:
            logs = session.query(FeedbackLog).filter(
                FeedbackLog.used_for_retraining == False
            ).all()
            return [l.to_dict() for l in logs]
        finally:
            session.close()

    def mark_feedback_retrained(self, feedback_ids):
        """Mark feedback as used for retraining."""
        session = self.Session()
        try:
            session.query(FeedbackLog).filter(
                FeedbackLog.id.in_(feedback_ids)
            ).update({FeedbackLog.used_for_retraining: True}, synchronize_session=False)
            session.commit()
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
