import csv
import hashlib
import json
import socket
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

source = Path('/root/Workspace/DiT/data_audit/manifests_v2/clean.csv')
digest = hashlib.sha256()
with source.open('rb') as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b''):
        digest.update(block)
rows = 0
characters = set()
literals = set()
slots = set()
cells = Counter()
with source.open(encoding='utf-8-sig', newline='') as handle:
    reader = csv.DictReader(handle)
    fields = reader.fieldnames
    for row in reader:
        rows += 1
        characters.add(row['character'])
        literals.add(row['character_literal'])
        slots.add((row['calligrapher_id'], row['script_id']))
        cells[(row['calligrapher_id'], row['script_id'], row['character'])] += 1
print(json.dumps({
    'captured_at_utc': datetime.now(timezone.utc).isoformat(),
    'hostname': socket.gethostname(),
    'mode': 'read_only_streaming_metadata',
    'source_path': str(source),
    'source_size_bytes': source.stat().st_size,
    'source_sha256': digest.hexdigest(),
    'rows': rows,
    'training_character_column': 'character',
    'training_character_unique_count': len(characters),
    'source_literal_column': 'character_literal',
    'source_literal_unique_count': len(literals),
    'writer_script_slots': len(slots),
    'writer_script_character_cells': len(cells),
    'singleton_cells': sum(count == 1 for count in cells.values()),
    'fields': fields,
}, ensure_ascii=False, sort_keys=True))
