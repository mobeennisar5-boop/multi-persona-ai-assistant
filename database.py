import sqlite3

DB_FILE = "chat_history.db"


def init_db():
    """Create the messages table if it doesn't already exist."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            persona TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def save_message(persona, role, content):
    """Save one message to the database. role is either 'user' or 'assistant'."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO messages (persona, role, content) VALUES (?, ?, ?)",
        (persona, role, content)
    )
    conn.commit()
    conn.close()


def load_all_messages():
    """Load every saved message, in the order they were sent."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("SELECT persona, role, content FROM messages ORDER BY id ASC")
    rows = cursor.fetchall()
    conn.close()
    return rows
