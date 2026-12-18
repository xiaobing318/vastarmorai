"""Keep release staging and final package inspection on the same privacy rules."""

import re


PRIVATE_DIRECTORIES = {".runtime", ".run", ".build-tools", ".venv", "logs", ".settings"}
PRIVATE_FILENAMES = {
    "admin-auth.json", "vastarmorai-secrets.json", "vastarmorai.local.json",
    "materials.registration.json", "materials.activation.json", "materials.migration.json",
    "materials-vectors.registration.json", "materials-embedding.json",
    "vastarmorai.conf", "vastarmorai.conf.bak",
    ".home.lock", "launcher.lock", "layout.json", "managed-configs.json", "runtime.json", "last-run.json",
    "buildconfig.local.json", "build-config.local.json",
    "buildconfig.json", "buildconfig.schema.json", "build-config.json", "build-config.schema.json",
}
# Exports have user-selected names. Cover sidecars, backups and quarantined caches too.
PRIVATE_SUFFIX = re.compile(r"(?:\.sqlite3(?:[-.].*)?|\.log(?:\.\d+)?)$", re.IGNORECASE)
