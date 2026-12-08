"""Run once before Compose; never upload generated secrets."""
from pathlib import Path
import secrets
p=Path(__file__).resolve().parent
files=[p/'.env',p/'init'/'02_reader.sql']
if any(f.exists() for f in files):
    raise SystemExit('Already prepared or partial setup; do not overwrite. Check both files locally.')
root,reader,redis=[secrets.token_hex(24) for _ in range(3)]
with files[0].open('x',encoding='ascii') as f:
    f.write(f'MYSQL_ROOT_PASSWORD={root}\nMYSQL_READER_PASSWORD={reader}\nREDIS_PASSWORD={redis}\n')
with files[1].open('x',encoding='ascii') as f:
    f.write(f"CREATE USER 'tattoo_reader'@'%' IDENTIFIED BY '{reader}';\nGRANT SELECT ON tattoo.* TO 'tattoo_reader'@'%';\n")
print('PASS local secrets created; do not upload .env or 02_reader.sql')
