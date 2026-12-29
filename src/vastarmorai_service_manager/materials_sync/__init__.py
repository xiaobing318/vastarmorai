"""Synchronize the bundled Chinese knowledge base independently of MCP readers."""

DATABASE_FILES = frozenset({
    "materials.registration.json", "materials.sqlite3", "materials.sqlite3-journal",
    "materials.sqlite3-wal", "materials.sqlite3-shm", "materials.migration.json", "materials.import.json",
})
VECTOR_DATABASE = "materials-vectors.sqlite3"
VECTOR_REGISTRATION = "materials-vectors.registration.json"
VECTOR_FILES = frozenset({
    VECTOR_REGISTRATION, VECTOR_DATABASE, VECTOR_DATABASE + "-journal", VECTOR_DATABASE + "-wal",
    VECTOR_DATABASE + "-shm",
})
