"""Local teaching authentication: independent account/audit DB credentials."""
import hashlib,hmac,secrets,time,os,re
from contextlib import closing
ITERATIONS=600_000
ROLES={'admin','sales','staff'}
PERMISSIONS={'admin':{'get_stock','get_price','get_quote','get_order'},'sales':{'get_stock','get_price','get_quote','get_order'},'staff':{'get_stock'}}

def password_hash(password,salt=None):
    salt=salt or secrets.token_hex(16)
    digest=hashlib.pbkdf2_hmac('sha256',password.encode('utf-8'),bytes.fromhex(salt),ITERATIONS).hex()
    return salt+'$'+digest

def verify(password,encoded):
    try: return hmac.compare_digest(password_hash(password,encoded.split('$')[0]),encoded)
    except (ValueError,TypeError,AttributeError): return False

def issue(uid,key):
    import jwt
    now=int(time.time()); return jwt.encode({'sub':uid,'iat':now,'exp':now+1800,'iss':'tattoo58','aud':'tattoo58-gateway','jti':secrets.token_hex(16)},key,algorithm='HS256')

def decode(token,key):
    import jwt
    d=jwt.decode(token,key,algorithms=['HS256'],issuer='tattoo58',audience='tattoo58-gateway',options={'require':['sub','iat','exp','iss','aud','jti']})
    if not isinstance(d['sub'],str) or not re.fullmatch('[0-9a-f]{32}',d['sub']): raise ValueError('invalid subject')
    return d['sub']

class Repo:
    def connect(self):
        import pymysql
        return pymysql.connect(host=os.getenv('MYSQL_HOST','mysql'),user='tattoo_identity',password=os.environ['MYSQL_IDENTITY_PASSWORD'],database='tattoo_identity',charset='utf8mb4',autocommit=True,connect_timeout=5,read_timeout=5,write_timeout=5,cursorclass=pymysql.cursors.DictCursor)
    def one(self,sql,args):
        with closing(self.connect()) as c,c.cursor() as cur:
            cur.execute(sql,args); return cur.fetchone()
    def by_name(self,name): return self.one('SELECT uid,username,password_hash,role FROM users WHERE username=%s',(name,))
    def by_uid(self,uid): return self.one('SELECT uid,username,password_hash,role FROM users WHERE uid=%s',(uid,))
    def create(self,name,password,role):
        import pymysql
        uid=secrets.token_hex(16); digest=password_hash(password)
        try:
            with closing(self.connect()) as c,c.cursor() as cur:
                cur.execute('INSERT INTO users(uid,username,password_hash,role) VALUES (%s,%s,%s,%s)',(uid,name,digest,role))
        except pymysql.err.IntegrityError as e:
            if e.args[0]==1062: raise ValueError('username exists') from None
            raise
        return {'uid':uid,'username':name,'role':role}
    def audit(self,request_id,actor,event,status):
        with closing(self.connect()) as c,c.cursor() as cur:
            cur.execute('INSERT INTO audit(request_id,actor,event,status) VALUES (%s,%s,%s,%s)',(request_id,actor,event,status))
    def recent(self):
        with closing(self.connect()) as c,c.cursor() as cur:
            cur.execute('SELECT request_id,actor,event,status,CAST(created_at AS CHAR) AS created_at FROM audit ORDER BY id DESC LIMIT 100'); return list(cur.fetchall())
    def health(self):
        self.one('SELECT COUNT(*) AS n FROM users',()); self.one('SELECT COUNT(*) AS n FROM audit',()); return True
