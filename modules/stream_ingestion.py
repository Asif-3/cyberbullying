"""
Module 1: Data Collection and Stream Ingestion Module
Simulates real-time social media data streaming using Python threading.
"""
import random
import time
import threading
import queue
from datetime import datetime


# Sample social media posts for simulation
SAMPLE_POSTS = {
    'cyberbullying': [
        {"text": "You're so ugly nobody would ever want to be your friend", "source": "twitter", "author": "user_anon_1"},
        {"text": "Kill yourself you worthless piece of trash nobody cares about you", "source": "twitter", "author": "troll_42"},
        {"text": "Lol look at this fat loser trying to act cool what a pathetic joke", "source": "reddit", "author": "meanperson"},
        {"text": "You're the dumbest person I've ever seen go die in a hole", "source": "facebook", "author": "bully_99"},
        {"text": "Everyone hates you just leave already nobody wants you here", "source": "twitter", "author": "hateful_user"},
        {"text": "What a disgusting freak you should be ashamed of yourself", "source": "reddit", "author": "toxic_commenter"},
        {"text": "You're so stupid it's honestly embarrassing how dumb you are", "source": "facebook", "author": "mean_kid"},
        {"text": "I hope something terrible happens to you today you deserve it", "source": "twitter", "author": "angry_person"},
        {"text": "Nobody likes you and nobody ever will you're completely worthless", "source": "reddit", "author": "cruel_user"},
        {"text": "You look like trash and everyone is laughing at you behind your back", "source": "facebook", "author": "bully_kid"},
        {"text": "Shut up you idiot your opinions are garbage just like you", "source": "twitter", "author": "rage_poster"},
        {"text": "You're a complete waste of space and oxygen", "source": "reddit", "author": "hostile_user"},
        {"text": "I hate people like you, you make me sick", "source": "twitter", "author": "angry_troll"},
        {"text": "Go back to where you came from you don't belong here", "source": "facebook", "author": "bigot_user"},
        {"text": "You'll never amount to anything you pathetic loser", "source": "reddit", "author": "mean_spirit"},
    ],
    'safe': [
        {"text": "Just had an amazing day at the park with friends! Life is beautiful", "source": "twitter", "author": "happy_user"},
        {"text": "Can anyone recommend a good book to read this weekend?", "source": "reddit", "author": "bookworm"},
        {"text": "Congratulations on your promotion! You truly deserve it!", "source": "facebook", "author": "supportive_friend"},
        {"text": "The sunset today was absolutely breathtaking, nature is incredible", "source": "twitter", "author": "nature_lover"},
        {"text": "Thank you all for the birthday wishes! Feeling so loved and grateful", "source": "facebook", "author": "birthday_person"},
        {"text": "Just finished a great workout session feeling energized and healthy", "source": "twitter", "author": "fitness_fan"},
        {"text": "This new recipe I tried turned out amazing, sharing with everyone!", "source": "reddit", "author": "home_chef"},
        {"text": "Sending love and positive vibes to everyone having a tough day", "source": "facebook", "author": "kind_soul"},
        {"text": "I'm so proud of my team for winning the science fair project", "source": "twitter", "author": "proud_teacher"},
        {"text": "Looking forward to the weekend plans with family!", "source": "facebook", "author": "family_person"},
        {"text": "What a great lecture today, learned so much about machine learning", "source": "reddit", "author": "student_123"},
        {"text": "Happy to help anyone who needs assistance with their homework", "source": "twitter", "author": "helpful_tutor"},
        {"text": "The community garden project is coming along beautifully", "source": "facebook", "author": "green_thumb"},
        {"text": "Just adopted a rescue puppy and my heart is so full right now", "source": "twitter", "author": "animal_lover"},
        {"text": "Great discussion in class today about renewable energy solutions", "source": "reddit", "author": "eco_student"},
    ]
}


class StreamSimulator:
    """Simulates real-time social media data streaming."""

    def __init__(self, buffer_size=100, bully_ratio=0.35):
        self.buffer = queue.Queue(maxsize=buffer_size)
        self.running = False
        self.thread = None
        self.bully_ratio = bully_ratio
        self.total_generated = 0
        self.stats = {'twitter': 0, 'reddit': 0, 'facebook': 0}

    def _generate_post(self):
        """Generate a simulated social media post."""
        is_bully = random.random() < self.bully_ratio
        category = 'cyberbullying' if is_bully else 'safe'
        post = random.choice(SAMPLE_POSTS[category]).copy()
        post['timestamp'] = datetime.utcnow().isoformat()
        post['stream_id'] = self.total_generated + 1
        self.total_generated += 1
        self.stats[post['source']] = self.stats.get(post['source'], 0) + 1
        return post

    def start(self, interval=2):
        """Start the stream simulator."""
        if self.running:
            return
        self.running = True
        def _stream():
            while self.running:
                try:
                    post = self._generate_post()
                    if not self.buffer.full():
                        self.buffer.put(post, block=False)
                except queue.Full:
                    pass
                time.sleep(interval + random.uniform(-0.5, 0.5))
        self.thread = threading.Thread(target=_stream, daemon=True)
        self.thread.start()
        print("[Stream] Simulator started")

    def stop(self):
        """Stop the stream simulator."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=3)
        print("[Stream] Simulator stopped")

    def get_next(self):
        """Get next post from the stream buffer."""
        try:
            return self.buffer.get_nowait()
        except queue.Empty:
            return None

    def get_batch(self, count=5):
        """Get a batch of posts from the stream."""
        posts = []
        for _ in range(count):
            post = self.get_next()
            if post:
                posts.append(post)
        return posts

    def inject_post(self, text, source='manual', author='user'):
        """Manually inject a post into the stream."""
        post = {
            'text': text, 'source': source, 'author': author,
            'timestamp': datetime.utcnow().isoformat(),
            'stream_id': self.total_generated + 1
        }
        self.total_generated += 1
        try:
            self.buffer.put(post, block=False)
            return post
        except queue.Full:
            return None

    def get_status(self):
        """Get stream status."""
        return {
            'running': self.running,
            'buffer_size': self.buffer.qsize(),
            'total_generated': self.total_generated,
            'source_stats': self.stats
        }
