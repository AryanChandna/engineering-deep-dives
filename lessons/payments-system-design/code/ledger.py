"""Minimal double-entry ledger: integer minor units, idempotency keys,
reversals instead of updates, and a reconciliation pass. Stdlib only."""
import sqlite3, hashlib, json

db = sqlite3.connect(":memory:", isolation_level=None)
db.executescript("""
CREATE TABLE accounts(id TEXT PRIMARY KEY, kind TEXT NOT NULL,      -- asset|liability|revenue|expense
                      currency TEXT NOT NULL, balance INTEGER NOT NULL DEFAULT 0, version INTEGER NOT NULL DEFAULT 0);
CREATE TABLE journal(id INTEGER PRIMARY KEY, idem_key TEXT UNIQUE NOT NULL, req_hash TEXT NOT NULL,
                     memo TEXT, external_ref TEXT, reverses INTEGER REFERENCES journal(id));
CREATE TABLE entries(journal_id INTEGER NOT NULL REFERENCES journal(id), account TEXT NOT NULL REFERENCES accounts(id),
                     amount INTEGER NOT NULL);                       -- +debit / -credit, in paise
""")

def open_account(acc, kind, cur="INR"):
    db.execute("INSERT INTO accounts(id, kind, currency) VALUES (?,?,?)", (acc, kind, cur))

def post(idem_key, legs, memo="", external_ref=None, reverses=None):
    """legs: list of (account, amount_paise). Debits positive, credits negative. Must sum to 0."""
    if sum(a for _, a in legs) != 0:
        raise ValueError("unbalanced journal")
    req_hash = hashlib.sha256(json.dumps([legs, memo, external_ref], sort_keys=True).encode()).hexdigest()
    db.execute("BEGIN IMMEDIATE")                                    # serialize writers (row locks in Postgres)
    try:
        row = db.execute("SELECT id, req_hash FROM journal WHERE idem_key=?", (idem_key,)).fetchone()
        if row:                                                      # replay of the same key
            db.execute("ROLLBACK")
            if row[1] != req_hash:
                raise ValueError("idempotency key reused with a different request")
            return row[0], "replayed"
        jid = db.execute("INSERT INTO journal(idem_key, req_hash, memo, external_ref, reverses) VALUES (?,?,?,?,?)",
                         (idem_key, req_hash, memo, external_ref, reverses)).lastrowid
        for acc, amt in legs:
            db.execute("INSERT INTO entries VALUES (?,?,?)", (jid, acc, amt))
            db.execute("UPDATE accounts SET balance = balance + ?, version = version + 1 WHERE id=?", (amt, acc))
        db.execute("COMMIT")
        return jid, "posted"
    except Exception:
        db.execute("ROLLBACK"); raise

def reverse(idem_key, jid, memo="reversal"):
    legs = [(a, -amt) for a, amt in db.execute("SELECT account, amount FROM entries WHERE journal_id=?", (jid,))]
    return post(idem_key, legs, memo, reverses=jid)

def bal(acc): return db.execute("SELECT balance FROM accounts WHERE id=?", (acc,)).fetchone()[0]

# Chart of accounts for a marketplace that collects through a PSP
open_account("psp_receivable", "asset")          # money the PSP owes us
open_account("bank", "asset")
open_account("merchant_payable", "liability")    # money we owe the merchant
open_account("fee_revenue", "revenue")
open_account("psp_fee_expense", "expense")

# 1) Customer pays Rs 1,000.00 for order 42; we keep a 2% fee; the PSP charges us 1.8%
legs = [("psp_receivable", 100000 - 1800), ("psp_fee_expense", 1800),
        ("merchant_payable", -98000), ("fee_revenue", -2000)]
print(post("order-42-capture", legs, "capture order 42", external_ref="pay_ABC"))
print(post("order-42-capture", legs, "capture order 42", external_ref="pay_ABC"))   # client retry -> replayed
# 2) Another order, later refunded with a reversal (never UPDATE or DELETE history)
j2, _ = post("order-43-capture", [("psp_receivable", 49100), ("psp_fee_expense", 900),
                                   ("merchant_payable", -49000), ("fee_revenue", -1000)], "capture 43", "pay_DEF")
reverse("order-43-refund", j2)
# 3) The PSP settles order 42 to our bank
post("settle-2026-12-03", [("bank", 98200), ("psp_receivable", -98200)], "PSP settlement", "stl_001")

total = db.execute("SELECT SUM(amount) FROM entries").fetchone()[0]
print("sum of all entries (must be 0):", total)
print({a: bal(a) for a in ["bank", "psp_receivable", "merchant_payable", "fee_revenue", "psp_fee_expense"]})

# 4) Reconciliation: our live captures vs the PSP's settlement report
psp_report = [{"ref": "pay_ABC", "net": 98200}, {"ref": "pay_XYZ", "net": 5000}]   # pay_XYZ unknown to us
ours = {r: n for r, n in db.execute(
    "SELECT j.external_ref, e.amount FROM journal j JOIN entries e ON e.journal_id=j.id "
    "WHERE e.account='psp_receivable' AND e.amount>0 AND j.reverses IS NULL "
    "AND j.id NOT IN (SELECT reverses FROM journal WHERE reverses IS NOT NULL)")}
theirs = {r["ref"]: r["net"] for r in psp_report}
for ref in sorted(ours.keys() | theirs.keys()):
    a, b = ours.get(ref), theirs.get(ref)
    status = "matched" if a == b else ("missing_in_psp" if b is None else "missing_in_ledger" if a is None else "amount_mismatch")
    print(f"{ref}: ledger={a} psp={b} -> {status}")
