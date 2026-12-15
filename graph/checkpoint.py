
import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver

from config.settings import MEMORY_DB_PATH


# Create SQLite connection
connection = sqlite3.connect(
    MEMORY_DB_PATH,
    check_same_thread=False
)

# Initialize checkpoint saver
checkpointer = SqliteSaver(connection)

# Create required database tables
checkpointer.setup()


def close_checkpoint():

    connection.close()
