"""One-time setup. No secret is printed. Run from Windows or WSL Python."""
from pathlib import Path
import secrets,sys
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p/'scripts'))
from lesson58_auth import password_hash
paths=[p/'.env',p/'init'/'02_reader.sql',p/'init'/'03_identity.sql',p/'admin_password.txt']
if any(x.exists() for x in paths): raise SystemExit('Already prepared or partial setup; do not overwrite existing credentials.')
root,reader,redis,identity,jwt,erp,rag=[secrets.token_hex(32) for _ in range(7)]
admin=secrets.token_hex(16); uid=secrets.token_hex(16); hashed=password_hash(admin)
contents=[f'MYSQL_ROOT_PASSWORD={root}\nMYSQL_READER_PASSWORD={reader}\nREDIS_PASSWORD={redis}\nMYSQL_IDENTITY_PASSWORD={identity}\nJWT_SECRET={jwt}\nERP_TOKEN={erp}\nRAG_TOKEN={rag}\n',f"CREATE USER 'tattoo_reader'@'%' IDENTIFIED BY '{reader}';\nGRANT SELECT ON tattoo.* TO 'tattoo_reader'@'%';\n",f"""CREATE DATABASE tattoo_identity;
USE tattoo_identity;
CREATE TABLE users(uid CHAR(32) PRIMARY KEY, username VARCHAR(40) UNIQUE NOT NULL, password_hash VARCHAR(97) NOT NULL, role ENUM('admin','sales','staff') NOT NULL);
CREATE TABLE audit(id BIGINT AUTO_INCREMENT PRIMARY KEY, request_id CHAR(32) NOT NULL, actor CHAR(32) NULL, event VARCHAR(32) NOT NULL, status VARCHAR(32) NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
INSERT INTO users VALUES ('{uid}','admin','{hashed}','admin');
CREATE USER 'tattoo_identity'@'%' IDENTIFIED BY '{identity}';
GRANT SELECT, INSERT ON tattoo_identity.users TO 'tattoo_identity'@'%';
GRANT SELECT, INSERT ON tattoo_identity.audit TO 'tattoo_identity'@'%';
""",admin+'\n']
for path,content in zip(paths,contents):
    with path.open('x',encoding='ascii') as f: f.write(content)
print('PASS secrets created. Local admin password: admin_password.txt (do not share).')
